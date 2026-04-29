"""
MapSDFEncoder: Encodes SDF grids into global conditioning vectors for ControlNet.

Design 2 (FiLM conditioning):
    SDF [B, C, H, W]  -->  CNN  -->  [B, hidden_dim, H', W']
                                          |
                                    global avg pool
                                          |
                                     [B, hidden_dim]
                                          |
                                    projection MLP
                                          |
                                       [B, cond_dim]  (default: 32)

The output is added to the time embedding: cond_emb = t_emb + sdf_emb
and passed to all ResNet blocks via FiLM modulation.

This design:
- Avoids cross-domain mapping (2D SDF -> 1D trajectory)
- Uses the same conditioning mechanism the base model already uses for time
- Scale parameter is NOT used (SDF already encodes scaled geometry)

See TEMPORAL_UNET_ARCHITECTURE.md for full design rationale.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def _group_norm_n_groups(n_channels, target_n_groups=8):
    if n_channels < target_n_groups:
        return 1
    for n_groups in range(target_n_groups, target_n_groups + 10):
        if n_channels % n_groups == 0:
            return n_groups
    return 1


def resize_sdf(sdf_tensor, target_size=64):
    """
    Legacy helper: resize single-channel SDF grid to target size.

    This helper is kept for backward compatibility with the legacy
    single-channel cache path.

    Args:
        sdf_tensor: SDF grid, one of:
            - [H, W]           (single grid)
            - [1, H, W]        (single grid with channel dim)
            - [B, 1, H, W]     (batched)
            - [B, H, W]        (batched, no channel dim)
        target_size: Target spatial resolution (default: 64)

    Returns:
        Resized SDF [B, 1, target_size, target_size] or [1, 1, target_size, target_size]
    """
    # Normalize to [B, 1, H, W]
    if sdf_tensor.dim() == 2:
        sdf_tensor = sdf_tensor.unsqueeze(0).unsqueeze(0)  # [H, W] -> [1, 1, H, W]
    elif sdf_tensor.dim() == 3:
        if sdf_tensor.shape[0] == 1:
            # [1, H, W] -> [1, 1, H, W]
            sdf_tensor = sdf_tensor.unsqueeze(0)
        else:
            # [B, H, W] -> [B, 1, H, W]
            sdf_tensor = sdf_tensor.unsqueeze(1)
    # else: already [B, 1, H, W]

    if sdf_tensor.shape[-1] == target_size and sdf_tensor.shape[-2] == target_size:
        return sdf_tensor

    return F.interpolate(
        sdf_tensor.float(),
        size=(target_size, target_size),
        mode='bilinear',
        align_corners=False,
    )


def _expand_batch_tensor(tensor, batch_size, expected_shape, name, device, dtype):
    if tensor is None:
        raise ValueError(f'{name} is required for spatial SDF conditioning.')
    if not torch.is_tensor(tensor):
        tensor = torch.tensor(tensor, device=device, dtype=dtype)
    else:
        tensor = tensor.to(device=device, dtype=dtype)

    if tuple(tensor.shape) == expected_shape:
        tensor = tensor.unsqueeze(0)

    if tensor.dim() < 1 or tensor.shape[1:] != expected_shape:
        raise ValueError(
            f'Expected {name} with shape {expected_shape} or [B, {", ".join(str(s) for s in expected_shape)}], '
            f'got {tuple(tensor.shape)}'
        )
    if tensor.shape[0] == 1 and batch_size != 1:
        tensor = tensor.expand(batch_size, *tensor.shape[1:])
    elif tensor.shape[0] != batch_size:
        raise ValueError(f'Expected {name} batch size 1 or {batch_size}, got {tensor.shape[0]}')
    return tensor


def normalized_positions_to_world(positions_normalized, traj_pos_mins, traj_pos_maxs, clamp=True):
    if positions_normalized.dim() != 3:
        raise ValueError(
            f'Expected normalized positions with shape [B, T, D], got {tuple(positions_normalized.shape)}'
        )

    batch_size = positions_normalized.shape[0]
    pos_dim = positions_normalized.shape[-1]
    device = positions_normalized.device
    dtype = positions_normalized.dtype

    coords = positions_normalized.detach()
    if clamp:
        coords = coords.clamp(-1.0, 1.0)

    traj_pos_mins = _expand_batch_tensor(
        traj_pos_mins, batch_size, (pos_dim,), 'traj_pos_mins', device, dtype
    )
    traj_pos_maxs = _expand_batch_tensor(
        traj_pos_maxs, batch_size, (pos_dim,), 'traj_pos_maxs', device, dtype
    )

    return (coords + 1.0) * 0.5 * (traj_pos_maxs[:, None, :] - traj_pos_mins[:, None, :]) + traj_pos_mins[:, None, :]


def world_to_grid_sample_coords(positions_world, sdf_limits, clamp=True):
    if positions_world.dim() != 3:
        raise ValueError(f'Expected world positions with shape [B, T, D], got {tuple(positions_world.shape)}')

    batch_size = positions_world.shape[0]
    pos_dim = positions_world.shape[-1]
    device = positions_world.device
    dtype = positions_world.dtype
    sdf_limits = _expand_batch_tensor(
        sdf_limits, batch_size, (2, pos_dim), 'sdf_limits', device, dtype
    )

    lower = sdf_limits[:, 0, :]
    upper = sdf_limits[:, 1, :]
    grid_coords = 2.0 * (positions_world - lower[:, None, :]) / (upper[:, None, :] - lower[:, None, :]) - 1.0
    if clamp:
        grid_coords = grid_coords.clamp(-1.0, 1.0)
    return grid_coords


def normalized_positions_to_grid_sample_coords(
    positions_normalized,
    traj_pos_mins,
    traj_pos_maxs,
    sdf_limits,
    clamp=True,
):
    positions_world = normalized_positions_to_world(
        positions_normalized, traj_pos_mins=traj_pos_mins, traj_pos_maxs=traj_pos_maxs, clamp=clamp
    )
    return world_to_grid_sample_coords(positions_world, sdf_limits=sdf_limits, clamp=clamp)


def interpolate_waypoint_coords(grid_coords, target_length):
    if grid_coords.dim() != 3 or grid_coords.shape[-1] != 2:
        raise ValueError(f'Expected grid coords with shape [B, T, 2], got {tuple(grid_coords.shape)}')
    if target_length <= 0:
        raise ValueError(f'target_length must be positive, got {target_length}')
    if grid_coords.shape[1] == target_length:
        return grid_coords

    coords = grid_coords.transpose(1, 2)
    coords = F.interpolate(coords, size=target_length, mode='linear', align_corners=True)
    return coords.transpose(1, 2)


def sample_feature_sequence(feature_map, grid_coords):
    if feature_map.dim() != 4:
        raise ValueError(f'Expected feature map with shape [B, C, H, W], got {tuple(feature_map.shape)}')
    if grid_coords.dim() != 3 or grid_coords.shape[-1] != 2:
        raise ValueError(f'Expected grid coords with shape [B, T, 2], got {tuple(grid_coords.shape)}')
    if feature_map.shape[0] != grid_coords.shape[0]:
        raise ValueError(
            f'Feature map and coords batch sizes must match, got {feature_map.shape[0]} and {grid_coords.shape[0]}'
        )

    grid = grid_coords.view(grid_coords.shape[0], grid_coords.shape[1], 1, 2)
    sampled = F.grid_sample(
        feature_map,
        grid,
        mode='bilinear',
        padding_mode='border',
        align_corners=True,
    )
    return sampled.squeeze(-1).contiguous()


class SDFSpatialPyramid2D(nn.Module):
    def __init__(self, in_channels=2, pyramid_channels=(64, 128, 256)):
        super().__init__()
        if len(pyramid_channels) != 3:
            raise ValueError(f'pyramid_channels must have 3 entries, got {pyramid_channels}')

        p32_channels, p16_channels, p8_channels = pyramid_channels
        self.in_channels = in_channels
        self.pyramid_channels = tuple(pyramid_channels)

        self.conv128 = self._conv_block(in_channels, 32)
        self.conv64 = self._conv_block(32, 64)
        self.conv32 = self._conv_block(64, p32_channels)
        self.conv16 = self._conv_block(p32_channels, p16_channels)
        self.conv8 = self._conv_block(p16_channels, p8_channels)

    @staticmethod
    def _conv_block(in_channels, out_channels):
        return nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(_group_norm_n_groups(out_channels), out_channels),
            nn.SiLU(),
        )

    def forward(self, sdf_grid):
        if sdf_grid.dim() != 4:
            raise ValueError(f'Expected sdf_grid with shape [B, C, H, W], got {tuple(sdf_grid.shape)}')
        if sdf_grid.shape[1] != self.in_channels:
            raise ValueError(f'Expected sdf_grid with {self.in_channels} channels, got {sdf_grid.shape[1]}')

        x = self.conv128(sdf_grid)
        x = self.conv64(x)
        p32 = self.conv32(x)
        p16 = self.conv16(p32)
        p8 = self.conv8(p16)
        return {'p32': p32, 'p16': p16, 'p8': p8}


class WaypointFeatureSampler(nn.Module):
    def forward(
        self,
        pyramid_features,
        x_normalized,
        sdf_limits,
        traj_pos_mins,
        traj_pos_maxs,
        target_lengths,
    ):
        if len(target_lengths) != 3:
            raise ValueError(f'target_lengths must have 3 entries, got {target_lengths}')
        if x_normalized.dim() != 3 or x_normalized.shape[-1] < 2:
            raise ValueError(f'Expected trajectory with shape [B, T, state_dim>=2], got {tuple(x_normalized.shape)}')

        grid_coords_64 = normalized_positions_to_grid_sample_coords(
            x_normalized[..., :2],
            traj_pos_mins=traj_pos_mins,
            traj_pos_maxs=traj_pos_maxs,
            sdf_limits=sdf_limits,
            clamp=True,
        )

        coords32 = interpolate_waypoint_coords(grid_coords_64, target_lengths[0])
        coords16 = interpolate_waypoint_coords(grid_coords_64, target_lengths[1])
        coords8 = interpolate_waypoint_coords(grid_coords_64, target_lengths[2])

        return {
            's32': sample_feature_sequence(pyramid_features['p32'], coords32),
            's16': sample_feature_sequence(pyramid_features['p16'], coords16),
            's8': sample_feature_sequence(pyramid_features['p8'], coords8),
        }


class MapSDFEncoder(nn.Module):
    """
    Encodes SDF grid into a global conditioning vector via CNN + pooling.

    Design 2 (FiLM): SDF -> CNN -> global avg pool -> projection -> [B, cond_dim]
    The output is added to the time embedding for FiLM conditioning of ResNet blocks.

    Architecture:
        CNN (4 layers):
            [B, C, H, W] -> [B, 32, H/2, W/2] -> [B, 64, H/4, W/4]
                          -> [B, hidden_dim, H/8, W/8] -> [B, hidden_dim, H/8, W/8]
        Global average pool:
            [B, hidden_dim, H/8, W/8] -> [B, hidden_dim]
        Projection MLP:
            [B, hidden_dim] -> [B, cond_dim]

    Args:
        cond_dim: Output dimension, must match time_emb_dim of the base model (default: 32)
        hidden_dim: Internal CNN channel width (default: 256)
        in_channels: Number of input map channels (default: 1)
    """

    def __init__(self, cond_dim=32, hidden_dim=256, in_channels=1):
        super().__init__()

        self.cond_dim = cond_dim
        self.hidden_dim = hidden_dim
        self.in_channels = in_channels

        # CNN: [B, C, H, W] -> [B, hidden_dim, H/8, W/8]
        self.cnn = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=2, padding=1),
            nn.SiLU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.SiLU(),
            nn.Conv2d(64, hidden_dim, kernel_size=3, stride=2, padding=1),
            nn.SiLU(),
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=1),
        )

        # Projection MLP: [B, hidden_dim] -> [B, cond_dim]
        self.projection = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 4),
            nn.SiLU(),
            nn.Linear(hidden_dim // 4, cond_dim),
        )

    def forward(self, sdf_grid):
        """
        Encode SDF grid into a global conditioning vector.

        Args:
            sdf_grid: [B, C, H, W]

        Returns:
            sdf_emb: [B, cond_dim] - Global conditioning vector to add to time embedding
        """
        if sdf_grid.dim() != 4:
            raise ValueError(f'Expected sdf_grid with shape [B, C, H, W], got {tuple(sdf_grid.shape)}')
        if sdf_grid.shape[1] != self.in_channels:
            raise ValueError(
                f'Expected sdf_grid with {self.in_channels} channels, got {sdf_grid.shape[1]}'
            )

        features = self.cnn(sdf_grid)               # [B, hidden_dim, H/8, W/8]
        global_vec = features.mean(dim=[2, 3])       # [B, hidden_dim]
        sdf_emb = self.projection(global_vec)        # [B, cond_dim]
        return sdf_emb
