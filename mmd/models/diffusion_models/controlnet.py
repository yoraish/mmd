"""
ControlNet adapter for MMD TemporalUnet.

Modes (see TEMPORAL_UNET_ARCHITECTURE.md for full rationale):
- legacy_global: old MapSDFEncoder -> cond_emb = t_emb + sdf_emb path for checkpoint compatibility
- spatial: SDFSpatialPyramid2D -> waypoint grid_sample -> zero-init map adapters
- No attention blocks (faithful copy of base model, which has self_attention=False)
- 3 down-block residuals (matching decoder level count; h[0] is never consumed)
- Scale parameter removed (SDF already encodes scaled geometry)

Legacy architecture:
    SDF [B,C,H,W] -> MapSDFEncoder -> sdf_emb [B,32]
                                            |
                              cond_emb = t_emb + sdf_emb  [B,32]
                                            |
                              ControlNet encoder (4 levels, no attention)
                                            |
                              3 ZeroConv residuals + 1 mid residual
                                            |
                              Inject into frozen base model decoder

Spatial architecture:
    SDF [B,2,256,256] -> SDFSpatialPyramid2D -> P32/P16/P8
    x_t positions -> world coords -> grid_sample(P*) -> S32/S16/S8
    copied ControlNet encoder + zero-init map adapters + zero conv residuals

Target configuration (EnvConveyor2D):
    conditioning_type = None
    cond_dim = time_emb_dim = 32
    dim_mults = (1, 2, 4, 8)
    dims = [4, 32, 64, 128, 256]
    4 encoder levels, 3 decoder levels
    self_attention = False
"""
import torch
import torch.nn as nn
import einops

from mmd.models.layers.layers import (
    ResidualTemporalBlock, TimeEncoder, Downsample1d, group_norm_n_groups
)
from mmd.models.helpers.map_encoder import MapSDFEncoder, SDFSpatialPyramid2D, WaypointFeatureSampler


CONTROLNET_CONDITIONING_LEGACY_GLOBAL = 'legacy_global'
CONTROLNET_CONDITIONING_SPATIAL = 'spatial'
CONTROLNET_CONDITIONING_MODES = {
    CONTROLNET_CONDITIONING_LEGACY_GLOBAL,
    CONTROLNET_CONDITIONING_SPATIAL,
}


class ZeroConv1d(nn.Module):
    """
    Zero-initialized 1D convolution.

    Ensures the ControlNet has no effect at training start — residuals are
    initially zero, so the model begins from the base model's behavior.
    This is a key component of the original ControlNet design.
    """

    def __init__(self, channels, out_channels=None):
        super().__init__()
        if out_channels is None:
            out_channels = channels
        self.conv = nn.Conv1d(channels, out_channels, kernel_size=1)
        nn.init.zeros_(self.conv.weight)
        nn.init.zeros_(self.conv.bias)

    def forward(self, x):
        return self.conv(x)


class MMDControlNet(nn.Module):
    """
    ControlNet adapter for MMD's TemporalUnet.

    Creates a trainable copy of the TemporalUnet's encoder + mid blocks,
    conditioned on SDF grids via FiLM (Design 2, Approach B).

    The ControlNet:
    1. Encodes SDF grid -> global vector [B, 32] via MapSDFEncoder
    2. Adds SDF embedding to time embedding: cond_emb = t_emb + sdf_emb
    3. Runs trajectory through trainable encoder copy with cond_emb
    4. Produces residuals via zero-initialized convolutions
    5. Residuals are injected into the frozen base model's decoder

    Only 3 down-block residuals are produced (for encoder levels 1, 2, 3),
    matching the 3 decoder levels. Encoder level 0's skip (h[0]) is never
    consumed by the decoder (asymmetric UNet design), so no residual is needed.

    Args:
        base_model: A TemporalUnet instance to copy architecture from
        cond_dim: Conditioning dimension (must match base model's time_emb_dim)
        sdf_encoder_hidden_dim: Hidden dimension for MapSDFEncoder CNN
        sdf_in_channels: Number of SDF map channels passed to MapSDFEncoder
    """

    def __init__(
        self,
        base_model,
        cond_dim=32,
        sdf_encoder_hidden_dim=256,
        sdf_in_channels=1,
        initialize_from_base=True,
        conditioning_mode=CONTROLNET_CONDITIONING_LEGACY_GLOBAL,
        use_zero_gated_global_context=True,
        spatial_pyramid_channels=(64, 128, 256),
        n_diffusion_steps=25,
        residual_timestep_gate_min=0.1,
    ):
        super().__init__()

        if conditioning_mode not in CONTROLNET_CONDITIONING_MODES:
            raise ValueError(
                f"Unknown conditioning_mode={conditioning_mode}. Expected one of {sorted(CONTROLNET_CONDITIONING_MODES)}"
            )

        # Extract architecture info from base model
        self.state_dim = base_model.state_dim
        self.cond_dim = cond_dim
        self.dims = self._extract_dims(base_model)
        self.sdf_in_channels = sdf_in_channels
        self.initialize_from_base = initialize_from_base
        self.conditioning_mode = conditioning_mode
        self.use_zero_gated_global_context = use_zero_gated_global_context
        self.spatial_pyramid_channels = tuple(spatial_pyramid_channels)
        self.n_diffusion_steps = int(n_diffusion_steps)
        self.residual_timestep_gate_min = float(residual_timestep_gate_min)
        # dims = [4, 32, 64, 128, 256] for dim_mults=(1,2,4,8)

        # Number of encoder levels and decoder levels
        self.n_encoder_levels = len(base_model.downs)
        self.n_decoder_levels = len(base_model.ups)
        # For dim_mults=(1,2,4,8): 4 encoder, 3 decoder

        # --- Map encoder ---
        if self.conditioning_mode == CONTROLNET_CONDITIONING_LEGACY_GLOBAL:
            self.map_encoder = MapSDFEncoder(
                cond_dim=cond_dim,
                hidden_dim=sdf_encoder_hidden_dim,
                in_channels=sdf_in_channels,
            )
        else:
            self.spatial_pyramid = SDFSpatialPyramid2D(
                in_channels=sdf_in_channels,
                pyramid_channels=self.spatial_pyramid_channels,
            )
            self.waypoint_sampler = WaypointFeatureSampler()

        # --- Time encoder (trainable copy, same architecture as base) ---
        self.control_time_mlp = TimeEncoder(32, cond_dim)

        # --- Control encoder blocks (trainable copies) ---
        self.control_downs = self._create_control_encoder(base_model)

        # --- Control mid blocks (trainable copies) ---
        mid_dim = self.dims[-1]
        self.control_mid_block1 = ResidualTemporalBlock(
            mid_dim, mid_dim, cond_dim, n_support_points=0
        )
        self.control_mid_block2 = ResidualTemporalBlock(
            mid_dim, mid_dim, cond_dim, n_support_points=0
        )

        # --- Zero convolutions ---
        # 3 down-block residuals (for encoder levels 1, 2, 3 — skipping level 0)
        self.zero_convs_down = nn.ModuleList([
            ZeroConv1d(self.dims[i + 1])
            for i in range(1, self.n_encoder_levels)
            # i=1 -> dims[2]=64, i=2 -> dims[3]=128, i=3 -> dims[4]=256
        ])

        # 1 mid-block residual
        self.zero_conv_mid = ZeroConv1d(mid_dim)

        if self.conditioning_mode == CONTROLNET_CONDITIONING_SPATIAL:
            expected_spatial_channels = tuple(self.dims[i + 1] for i in range(1, self.n_encoder_levels))
            if self.spatial_pyramid_channels != expected_spatial_channels:
                raise ValueError(
                    f'spatial_pyramid_channels={self.spatial_pyramid_channels} must match ControlNet residual '
                    f'channels {expected_spatial_channels}'
                )
            self.zero_map_adapters_down = nn.ModuleList([
                ZeroConv1d(self.dims[i + 1])
                for i in range(1, self.n_encoder_levels)
            ])
            self.zero_map_adapter_mid = ZeroConv1d(mid_dim)
            if self.use_zero_gated_global_context:
                self.global_context_projection = nn.Sequential(
                    nn.Linear(mid_dim, cond_dim),
                    nn.SiLU(),
                    nn.Linear(cond_dim, cond_dim),
                )
                self.global_context_gate = nn.Parameter(torch.zeros(1))

        if self.initialize_from_base:
            self._init_from_base_model(base_model)

        # Log architecture
        print(f"[MMDControlNet] Encoder levels: {self.n_encoder_levels}, "
              f"Decoder levels: {self.n_decoder_levels}")
        print(f"[MMDControlNet] Channel dims: {self.dims}")
        print(f"[MMDControlNet] Conditioning mode: {self.conditioning_mode}")
        print(f"[MMDControlNet] Down residuals: {self.n_decoder_levels} "
              f"(levels {list(range(1, self.n_encoder_levels))})")
        if self.conditioning_mode == CONTROLNET_CONDITIONING_LEGACY_GLOBAL:
            print(f"[MMDControlNet] SDF encoder: CNN -> pool -> [{cond_dim}] "
                  f"(hidden={sdf_encoder_hidden_dim}, in_channels={sdf_in_channels})")
        else:
            print(f"[MMDControlNet] Spatial SDF pyramid channels: {self.spatial_pyramid_channels} "
                  f"(in_channels={sdf_in_channels})")
            print(f"[MMDControlNet] Zero-gated global context: {self.use_zero_gated_global_context}")
        print(f"[MMDControlNet] Initialized from base weights: {self.initialize_from_base}")

    def _extract_dims(self, base_model):
        """Extract channel dimensions from base model's encoder blocks."""
        dims = [self.state_dim]
        for down_block in base_model.downs:
            resnet1 = down_block[0]
            out_channels = resnet1.blocks[1].block[0].out_channels
            dims.append(out_channels)
        return dims

    def _create_control_encoder(self, base_model):
        """
        Create trainable encoder blocks mirroring the base model.

        No self-attention or cross-attention blocks — faithful copy of the
        base model which has self_attention=False and conditioning_type=None.
        """
        control_downs = nn.ModuleList()

        for idx in range(self.n_encoder_levels):
            dim_in = self.dims[idx]
            dim_out = self.dims[idx + 1]
            is_last = idx >= self.n_encoder_levels - 1

            control_block = nn.ModuleList([
                ResidualTemporalBlock(dim_in, dim_out, self.cond_dim, n_support_points=0),
                ResidualTemporalBlock(dim_out, dim_out, self.cond_dim, n_support_points=0),
                Downsample1d(dim_out) if not is_last else nn.Identity(),
            ])
            control_downs.append(control_block)

        return control_downs

    @staticmethod
    def _copy_module_weights(target_module, source_module, module_name):
        target_state = target_module.state_dict()
        source_state = source_module.state_dict()

        if target_state.keys() != source_state.keys():
            raise ValueError(
                f"Cannot copy {module_name}: state_dict keys do not match. "
                f"Target keys: {list(target_state.keys())}, source keys: {list(source_state.keys())}"
            )

        for key, target_tensor in target_state.items():
            source_tensor = source_state[key]
            if target_tensor.shape != source_tensor.shape:
                raise ValueError(
                    f"Cannot copy {module_name}.{key}: shape mismatch "
                    f"target={tuple(target_tensor.shape)} source={tuple(source_tensor.shape)}"
                )

        target_module.load_state_dict(source_state, strict=True)

        copied_state = target_module.state_dict()
        for key, source_tensor in source_state.items():
            copied_tensor_cpu = copied_state[key].detach().cpu()
            source_tensor_cpu = source_tensor.detach().cpu()
            if not torch.equal(copied_tensor_cpu, source_tensor_cpu):
                raise RuntimeError(f"Failed to copy {module_name}.{key} from base model")

    def _init_from_base_model(self, base_model):
        if getattr(base_model, 'conditioning_type', None) is not None:
            raise ValueError(
                "MMDControlNet weight-copy initialization requires base_model.conditioning_type=None. "
                f"Got {base_model.conditioning_type}"
            )

        if len(base_model.downs) != self.n_encoder_levels:
            raise ValueError(
                f"Encoder depth mismatch: base_model has {len(base_model.downs)} levels, "
                f"ControlNet has {self.n_encoder_levels}"
            )

        if len(base_model.ups) != self.n_decoder_levels:
            raise ValueError(
                f"Decoder depth mismatch: base_model has {len(base_model.ups)} levels, "
                f"ControlNet expects {self.n_decoder_levels}"
            )

        base_cond_dim = base_model.downs[0][0].cond_mlp[1].in_features
        if base_cond_dim != self.cond_dim:
            raise ValueError(
                f"cond_dim mismatch: base model expects {base_cond_dim}, ControlNet is configured with {self.cond_dim}. "
                f"Set cond_dim={base_cond_dim} or disable initialize_from_base."
            )

        self._copy_module_weights(self.control_time_mlp, base_model.time_mlp, 'control_time_mlp')

        for idx in range(self.n_encoder_levels):
            base_block = base_model.downs[idx]
            if len(base_block) < 5:
                raise ValueError(
                    f"Unexpected base_model.downs[{idx}] structure. "
                    f"Expected at least 5 entries, got {len(base_block)}"
                )

            control_block = self.control_downs[idx]

            self._copy_module_weights(control_block[0], base_block[0], f'control_downs[{idx}][0]')
            self._copy_module_weights(control_block[1], base_block[1], f'control_downs[{idx}][1]')
            self._copy_module_weights(control_block[2], base_block[4], f'control_downs[{idx}][2]')

        self._copy_module_weights(self.control_mid_block1, base_model.mid_block1, 'control_mid_block1')
        self._copy_module_weights(self.control_mid_block2, base_model.mid_block2, 'control_mid_block2')

    def encode_spatial_pyramid(self, sdf_grid):
        if self.conditioning_mode != CONTROLNET_CONDITIONING_SPATIAL:
            raise RuntimeError('encode_spatial_pyramid is only available in spatial conditioning mode.')
        return self.spatial_pyramid(sdf_grid)

    @staticmethod
    def _expand_pyramid_features(pyramid_features, batch_size):
        expanded_features = {}
        for key, feature in pyramid_features.items():
            if feature.shape[0] == 1 and batch_size != 1:
                expanded_features[key] = feature.expand(batch_size, *feature.shape[1:])
            elif feature.shape[0] == batch_size:
                expanded_features[key] = feature
            else:
                raise ValueError(f'Pyramid feature {key} batch size must be 1 or {batch_size}, got {feature.shape[0]}')
        return expanded_features

    def _control_temporal_lengths(self, horizon):
        lengths = []
        current_length = horizon
        for idx in range(self.n_encoder_levels):
            if idx > 0:
                lengths.append(current_length)
            if idx < self.n_encoder_levels - 1:
                current_length = (current_length + 1) // 2
        return lengths

    def _get_spatial_conditioning(
        self,
        x,
        sdf_grid=None,
        sdf_limits=None,
        traj_pos_mins=None,
        traj_pos_maxs=None,
        pyramid_features=None,
    ):
        if pyramid_features is None:
            if sdf_grid is None:
                raise ValueError('spatial conditioning requires sdf_grid or precomputed pyramid_features.')
            pyramid_features = self.encode_spatial_pyramid(sdf_grid)

        pyramid_features = self._expand_pyramid_features(pyramid_features, x.shape[0])
        target_lengths = self._control_temporal_lengths(x.shape[1])
        spatial_sequences = self.waypoint_sampler(
            pyramid_features=pyramid_features,
            x_normalized=x,
            sdf_limits=sdf_limits,
            traj_pos_mins=traj_pos_mins,
            traj_pos_maxs=traj_pos_maxs,
            target_lengths=target_lengths,
        )
        return pyramid_features, [spatial_sequences['s32'], spatial_sequences['s16'], spatial_sequences['s8']]

    def _residual_timestep_gate(self, time):
        if self.conditioning_mode != CONTROLNET_CONDITIONING_SPATIAL:
            return None
        max_t = max(self.n_diffusion_steps - 1, 1)
        gate = 1.0 - time.float().clamp(0, max_t) / max_t
        gate = self.residual_timestep_gate_min + (1.0 - self.residual_timestep_gate_min) * gate
        return gate.view(-1, 1, 1)

    def _apply_residual_timestep_gate(self, residuals, time):
        gate = self._residual_timestep_gate(time)
        if gate is None:
            return residuals
        return [residual * gate for residual in residuals]

    def forward(
        self,
        x,
        time,
        sdf_emb=None,
        sdf_grid=None,
        sdf_limits=None,
        traj_pos_mins=None,
        traj_pos_maxs=None,
        pyramid_features=None,
        return_diagnostics=False,
    ):
        """
        Run ControlNet encoder to produce residuals for injection.

        Args:
            x: Noisy trajectory [B, H, state_dim] (same input as base model)
            time: Diffusion timestep [B]
            sdf_emb: Legacy global SDF embedding [B, cond_dim]
            sdf_grid: SDF grid [B, C, H, W] for spatial mode
            sdf_limits: SDF cache limits [B, 2, 2] or [2, 2]
            traj_pos_mins: Dataset-normalizer position mins [B, 2] or [2]
            traj_pos_maxs: Dataset-normalizer position maxs [B, 2] or [2]
            pyramid_features: Optional cached spatial pyramid features for inference
            return_diagnostics: If True, also return detached residual norm summaries

        Returns:
            down_residuals: List of 3 tensors for decoder skip injection
            mid_residual: Single tensor for mid-block injection
            diagnostics: Optional dict of detached scalar tensors when return_diagnostics=True
        """
        t_emb = self.control_time_mlp(time)   # [B, cond_dim]
        spatial_sequences = None
        pyramid_features_for_context = None

        if self.conditioning_mode == CONTROLNET_CONDITIONING_LEGACY_GLOBAL:
            if sdf_emb is None:
                raise ValueError('legacy_global conditioning requires sdf_emb.')
            cond_emb = t_emb + sdf_emb
        else:
            pyramid_features_for_context, spatial_sequences = self._get_spatial_conditioning(
                x,
                sdf_grid=sdf_grid,
                sdf_limits=sdf_limits,
                traj_pos_mins=traj_pos_mins,
                traj_pos_maxs=traj_pos_maxs,
                pyramid_features=pyramid_features,
            )
            cond_emb = t_emb
            if self.use_zero_gated_global_context:
                global_vec = pyramid_features_for_context['p8'].mean(dim=[2, 3])
                global_emb = self.global_context_projection(global_vec)
                cond_emb = cond_emb + self.global_context_gate * global_emb

        # Prepare trajectory: [B, H, C] -> [B, C, H]
        x_ctrl = einops.rearrange(x, 'b h c -> b c h')

        # Run through control encoder
        down_residuals = []
        for idx, block in enumerate(self.control_downs):
            resnet1, resnet2, downsample = block

            x_ctrl = resnet1(x_ctrl, cond_emb)
            if self.conditioning_mode == CONTROLNET_CONDITIONING_SPATIAL and idx > 0:
                map_residual = self.zero_map_adapters_down[idx - 1](spatial_sequences[idx - 1])
                if map_residual.shape != x_ctrl.shape:
                    raise ValueError(
                        f'Spatial map residual shape mismatch at level {idx}: '
                        f'map={tuple(map_residual.shape)} control={tuple(x_ctrl.shape)}'
                    )
                x_ctrl = x_ctrl + map_residual
            x_ctrl = resnet2(x_ctrl, cond_emb)

            # Produce residual for levels 1, 2, 3 (skip level 0)
            if idx > 0:
                residual = self.zero_convs_down[idx - 1](x_ctrl)
                down_residuals.append(residual)

            x_ctrl = downsample(x_ctrl)

        # Run through control mid blocks
        x_ctrl = self.control_mid_block1(x_ctrl, cond_emb)
        if self.conditioning_mode == CONTROLNET_CONDITIONING_SPATIAL:
            mid_map_residual = self.zero_map_adapter_mid(spatial_sequences[-1])
            if mid_map_residual.shape != x_ctrl.shape:
                raise ValueError(
                    f'Spatial mid residual shape mismatch: map={tuple(mid_map_residual.shape)} '
                    f'control={tuple(x_ctrl.shape)}'
                )
            x_ctrl = x_ctrl + mid_map_residual
        x_ctrl = self.control_mid_block2(x_ctrl, cond_emb)
        mid_residual = self.zero_conv_mid(x_ctrl)

        diagnostics = None
        if return_diagnostics:
            diagnostics = {
                'residual_down_pre_gate_norm_mean': torch.stack([
                    residual.detach().norm(dim=1).mean() for residual in down_residuals
                ]).mean(),
                'residual_mid_pre_gate_norm_mean': mid_residual.detach().norm(dim=1).mean(),
            }

        down_residuals = self._apply_residual_timestep_gate(down_residuals, time)
        mid_residual = self._apply_residual_timestep_gate([mid_residual], time)[0]

        if return_diagnostics:
            gate = self._residual_timestep_gate(time)
            if gate is not None:
                gate_flat = gate.view(-1).detach()
                diagnostics.update({
                    'residual_timestep_gate_mean': gate_flat.mean(),
                    'residual_timestep_gate_min_batch': gate_flat.min(),
                    'residual_timestep_gate_max_batch': gate_flat.max(),
                    'residual_down_post_gate_norm_mean': torch.stack([
                        residual.detach().norm(dim=1).mean() for residual in down_residuals
                    ]).mean(),
                    'residual_mid_post_gate_norm_mean': mid_residual.detach().norm(dim=1).mean(),
                })

        if return_diagnostics:
            return down_residuals, mid_residual, diagnostics
        return down_residuals, mid_residual

    def get_trainable_parameters(self):
        """Return all trainable parameters (everything in the ControlNet)."""
        return list(self.parameters())


class ControlledDiffusionModel(nn.Module):
    """
    Wrapper combining a frozen GaussianDiffusionModel with a trainable ControlNet.

    Handles the full pipeline:
    1. Encode SDF grid via ControlNet's MapSDFEncoder
    2. Run ControlNet encoder to produce residuals
    3. Inject residuals into frozen base model's forward pass
    4. Compute diffusion training loss

    Args:
        diffusion_model: GaussianDiffusionModel with pretrained TemporalUnet
        controlnet: MMDControlNet adapter
    """

    def __init__(self, diffusion_model, controlnet):
        super().__init__()
        self.diffusion_model = diffusion_model
        self.controlnet = controlnet

        # Freeze the entire diffusion model (UNet + diffusion params)
        for param in self.diffusion_model.parameters():
            param.requires_grad = False
        self.diffusion_model.eval()

    def forward(self, x, time, sdf_grid, sdf_limits=None, traj_pos_mins=None, traj_pos_maxs=None):
        """
        Forward pass: ControlNet encoder + frozen base model with residual injection.

        Args:
            x: Noisy trajectory [B, H, state_dim]
            time: Diffusion timestep [B]
            sdf_grid: SDF grid [B, C, H, W]

        Returns:
            Predicted noise (or denoised trajectory) [B, H, state_dim]
        """
        if self.controlnet.conditioning_mode == CONTROLNET_CONDITIONING_LEGACY_GLOBAL:
            # Encode SDF to global conditioning vector
            sdf_emb = self.controlnet.map_encoder(sdf_grid)  # [B, cond_dim]

            # Get residuals from ControlNet
            down_residuals, mid_residual = self.controlnet(x, time, sdf_emb=sdf_emb)
        else:
            down_residuals, mid_residual = self.controlnet(
                x,
                time,
                sdf_grid=sdf_grid,
                sdf_limits=sdf_limits,
                traj_pos_mins=traj_pos_mins,
                traj_pos_maxs=traj_pos_maxs,
            )

        # Run frozen base model with injected residuals
        output = self.diffusion_model.model(
            x, time, context=None,
            down_block_additional_residuals=down_residuals,
            mid_block_additional_residual=mid_residual,
        )

        return output

    def p_losses(self, x_start, t, hard_conds, sdf_grid, sdf_limits=None, traj_pos_mins=None, traj_pos_maxs=None):
        """
        Compute diffusion training loss with ControlNet conditioning.

        Args:
            x_start: Clean trajectory [B, H, state_dim]
            t: Diffusion timestep [B]
            hard_conds: Hard conditioning dict (start/goal constraints)
            sdf_grid: SDF grid [B, C, H, W]

        Returns:
            loss: Scalar MSE loss
        """
        from mmd.models.diffusion_models.sample_functions import apply_hard_conditioning

        noise = torch.randn_like(x_start)

        # Add noise to clean trajectory (q_sample from frozen diffusion model)
        x_noisy = self.diffusion_model.q_sample(x_start=x_start, t=t, noise=noise)
        x_noisy = apply_hard_conditioning(x_noisy, hard_conds)

        # Predict noise using ControlNet-augmented model
        x_recon = self.forward(
            x_noisy,
            t,
            sdf_grid,
            sdf_limits=sdf_limits,
            traj_pos_mins=traj_pos_mins,
            traj_pos_maxs=traj_pos_maxs,
        )
        x_recon = apply_hard_conditioning(x_recon, hard_conds)

        assert noise.shape == x_recon.shape

        if self.diffusion_model.predict_epsilon:
            loss = nn.functional.mse_loss(x_recon, noise)
        else:
            loss = nn.functional.mse_loss(x_recon, x_start)

        return loss

    def loss(self, x, hard_conds, sdf_grid, sdf_limits=None, traj_pos_mins=None, traj_pos_maxs=None):
        """
        Compute loss with randomly sampled timesteps.

        Args:
            x: Clean trajectory [B, H, state_dim]
            hard_conds: Hard conditioning dict
            sdf_grid: SDF grid [B, C, H, W]

        Returns:
            loss: Scalar MSE loss
        """
        batch_size = x.shape[0]
        t = torch.randint(
            0, self.diffusion_model.n_diffusion_steps,
            (batch_size,), device=x.device
        ).long()
        return self.p_losses(
            x,
            t,
            hard_conds,
            sdf_grid,
            sdf_limits=sdf_limits,
            traj_pos_mins=traj_pos_mins,
            traj_pos_maxs=traj_pos_maxs,
        )

    @torch.no_grad()
    def residual_diagnostics(self, x, hard_conds, sdf_grid, sdf_limits=None, traj_pos_mins=None, traj_pos_maxs=None):
        if self.controlnet.conditioning_mode != CONTROLNET_CONDITIONING_SPATIAL:
            return {}

        from mmd.models.diffusion_models.sample_functions import apply_hard_conditioning

        batch_size = x.shape[0]
        t = torch.randint(
            0, self.diffusion_model.n_diffusion_steps,
            (batch_size,), device=x.device
        ).long()
        noise = torch.randn_like(x)
        x_noisy = self.diffusion_model.q_sample(x_start=x, t=t, noise=noise)
        x_noisy = apply_hard_conditioning(x_noisy, hard_conds)

        _, _, diagnostics = self.controlnet(
            x_noisy,
            t,
            sdf_grid=sdf_grid,
            sdf_limits=sdf_limits,
            traj_pos_mins=traj_pos_mins,
            traj_pos_maxs=traj_pos_maxs,
            return_diagnostics=True,
        )
        return {key: float(value.detach().cpu().item()) for key, value in diagnostics.items()}

    def get_trainable_parameters(self):
        """Return only ControlNet's trainable parameters."""
        return self.controlnet.get_trainable_parameters()

    def train(self, mode=True):
        """Override to keep base diffusion model always frozen/eval."""
        super().train(mode)
        self.diffusion_model.eval()
        self.controlnet.train(mode)
        return self


class ControlNetInferenceWrapper(nn.Module):
    """
    Inference-time wrapper combining a frozen TemporalUnet with a trained ControlNet.

    This wrapper replaces the TemporalUnet stored in GaussianDiffusionModel.model
    while preserving the same call signature: forward(x, time, context). During
    each denoising step it:

    1. Expands a pre-computed SDF embedding to the current batch size
    2. Runs the ControlNet encoder on the same noisy trajectory fed to the base UNet
    3. Scales the resulting residuals
    4. Injects them into the frozen base model through the existing ControlNet hooks

    The SDF grid is fixed for an MPD planner instance, so its embedding is computed
    once during initialization rather than once per diffusion step.
    """

    def __init__(
        self,
        base_model,
        controlnet,
        sdf_grid,
        control_scale=1.0,
        sdf_limits=None,
        traj_pos_mins=None,
        traj_pos_maxs=None,
    ):
        super().__init__()

        self.base_model = base_model
        self.controlnet = controlnet
        self.state_dim = base_model.state_dim
        self.control_scale = control_scale

        sdf_grid = sdf_grid.detach().float()
        expected_channels = self.controlnet.sdf_in_channels
        if sdf_grid.dim() != 4 or sdf_grid.shape[1] != expected_channels:
            raise ValueError(
                f"Expected sdf_grid with shape [B, {expected_channels}, H, W], got {tuple(sdf_grid.shape)}"
            )
        if sdf_grid.shape[0] != 1:
            raise ValueError(
                f"Expected a single cached SDF grid with batch size 1, got {sdf_grid.shape[0]}"
            )

        self.register_buffer('sdf_grid', sdf_grid, persistent=False)

        if self.controlnet.conditioning_mode == CONTROLNET_CONDITIONING_LEGACY_GLOBAL:
            with torch.no_grad():
                sdf_emb = self.controlnet.map_encoder(self.sdf_grid)
            self.register_buffer('sdf_emb', sdf_emb.detach(), persistent=False)
        else:
            sdf_limits = self._prepare_single_batch_tensor(sdf_limits, (2, 2), 'sdf_limits', sdf_grid)
            traj_pos_mins = self._prepare_single_batch_tensor(traj_pos_mins, (2,), 'traj_pos_mins', sdf_grid)
            traj_pos_maxs = self._prepare_single_batch_tensor(traj_pos_maxs, (2,), 'traj_pos_maxs', sdf_grid)
            self.register_buffer('sdf_limits', sdf_limits, persistent=False)
            self.register_buffer('traj_pos_mins', traj_pos_mins, persistent=False)
            self.register_buffer('traj_pos_maxs', traj_pos_maxs, persistent=False)
            with torch.no_grad():
                pyramid_features = self.controlnet.encode_spatial_pyramid(self.sdf_grid)
            self.register_buffer('pyramid_p32', pyramid_features['p32'].detach(), persistent=False)
            self.register_buffer('pyramid_p16', pyramid_features['p16'].detach(), persistent=False)
            self.register_buffer('pyramid_p8', pyramid_features['p8'].detach(), persistent=False)

        self.base_model.eval()
        self.controlnet.eval()

    @staticmethod
    def _prepare_single_batch_tensor(tensor, expected_shape, name, reference_tensor):
        if tensor is None:
            raise ValueError(f'{name} is required for spatial ControlNet inference.')
        if not torch.is_tensor(tensor):
            tensor = torch.tensor(tensor, device=reference_tensor.device, dtype=reference_tensor.dtype)
        else:
            tensor = tensor.to(device=reference_tensor.device, dtype=reference_tensor.dtype)
        if tuple(tensor.shape) == expected_shape:
            tensor = tensor.unsqueeze(0)
        if tuple(tensor.shape) != (1, *expected_shape):
            raise ValueError(f'Expected {name} with shape {expected_shape} or [1, *{expected_shape}], got {tuple(tensor.shape)}')
        return tensor.detach()

    def forward(self, x, time, context):
        batch_size = x.shape[0]
        if self.controlnet.conditioning_mode == CONTROLNET_CONDITIONING_LEGACY_GLOBAL:
            sdf_emb = self.sdf_emb.expand(batch_size, -1)
            down_residuals, mid_residual = self.controlnet(x, time, sdf_emb=sdf_emb)
        else:
            pyramid_features = {
                'p32': self.pyramid_p32,
                'p16': self.pyramid_p16,
                'p8': self.pyramid_p8,
            }
            down_residuals, mid_residual = self.controlnet(
                x,
                time,
                pyramid_features=pyramid_features,
                sdf_limits=self.sdf_limits,
                traj_pos_mins=self.traj_pos_mins,
                traj_pos_maxs=self.traj_pos_maxs,
            )

        if self.control_scale != 1.0:
            down_residuals = [residual * self.control_scale for residual in down_residuals]
            mid_residual = mid_residual * self.control_scale

        return self.base_model(
            x, time, context,
            down_block_additional_residuals=down_residuals,
            mid_block_additional_residual=mid_residual,
        )

    def train(self, mode=True):
        super().train(mode)
        self.base_model.eval()
        self.controlnet.eval()
        return self
