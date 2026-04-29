"""
Training script for ControlNet adapter on MMD trajectory diffusion model.

This script:
1. Loads a pretrained TemporalUnet/GaussianDiffusionModel (frozen)
2. Creates an MMDControlNet adapter (spatial pyramid by default, legacy global available)
3. Trains only the ControlNet parameters (SDF encoder + control encoder + zero convs)
4. Saves checkpoints of the ControlNet

Design choices:
- New default: spatial SDF pyramid sampled at current noisy waypoint positions
- Legacy global mode is retained only for old checkpoint compatibility
- No attention blocks (faithful copy of base model)
- 3 down-block residuals (matching decoder levels)
- Scale parameter removed (SDF already encodes geometry)

Usage:
    python train_controlnet.py

Note:
    Requires:
    - Path to pretrained model (pretrained_model_dir)
    - Dataset with SDF grids (ControlNetTrajectoryDataset)
    - Pre-computed SDF cache for the target environment
"""
import os
import copy
import torch
import wandb
import numpy as np
import yaml
from math import ceil
from tqdm.autonotebook import tqdm
from collections import defaultdict

from experiment_launcher import single_experiment_yaml, run_experiment
from mmd import trainer
from mmd.models import UNET_DIM_MULTS, TemporalUnet
from mmd.models.diffusion_models.controlnet import MMDControlNet, ControlledDiffusionModel
from mmd.models.diffusion_models.diffusion_model_base import GaussianDiffusionModel
from mmd import datasets
from mmd.trainer import get_model
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader
from mmd.trainer.train_loaders import stratified_split_by_scale
from mmd.trainer.trainer import save_model_to_disk, EMA
from torch_robotics.torch_utils.seed import fix_random_seed
from torch_robotics.torch_utils.torch_utils import get_torch_device, dict_to_device, to_numpy
from torch_robotics.torch_utils.torch_timer import TimerCUDA

os.environ["HDF5_USE_FILE_LOCKING"] = "FALSE"


def controlnet_loss_fn(model, batch_dict, dataset):
    """
    Loss function for ControlNet training.

    Args:
        model: ControlledDiffusionModel instance
        batch_dict: Dictionary from dataloader containing:
            - '{field_key_traj}_normalized': trajectory [B, H, state_dim]
            - 'hard_conds': dict of hard conditioning
            - 'sdf_grid': SDF grid [B, C, H, W]
        dataset: Dataset object (for field_key_traj)

    Returns:
        losses: Dictionary of loss values
        info: Dictionary of additional info
    """
    # Get trajectory (use normalized key, matching base training code)
    traj_key = f'{dataset.field_key_traj}_normalized'
    traj = batch_dict[traj_key]
    hard_conds = batch_dict.get('hard_conds', {})

    # Get SDF grid from batch
    sdf_grid = batch_dict['sdf_grid']  # [B, C, H, W]
    sdf_limits = batch_dict.get('sdf_limits')
    traj_pos_mins = batch_dict.get('traj_pos_mins')
    traj_pos_maxs = batch_dict.get('traj_pos_maxs')

    # Compute diffusion loss with ControlNet conditioning
    loss = model.loss(
        traj,
        hard_conds,
        sdf_grid,
        sdf_limits=sdf_limits,
        traj_pos_mins=traj_pos_mins,
        traj_pos_maxs=traj_pos_maxs,
    )

    losses = {'controlnet_loss': loss}
    info = {}

    return losses, info


def save_controlnet_to_disk(controlnet, epoch, total_steps, checkpoints_dir):
    """Save only ControlNet parameters to disk."""
    # Save ControlNet state dict (current)
    torch.save(
        controlnet.state_dict(),
        os.path.join(checkpoints_dir, 'controlnet_current_state_dict.pth')
    )
    # Save ControlNet state dict (versioned)
    torch.save(
        controlnet.state_dict(),
        os.path.join(checkpoints_dir, f'controlnet_epoch_{epoch:04d}_iter_{total_steps:06d}_state_dict.pth')
    )
    # Save full ControlNet model object
    torch.save(
        controlnet,
        os.path.join(checkpoints_dir, 'controlnet_current.pth')
    )


def save_controlnet_config(results_dir, controlnet, dataset, config):
    sdf_limits_by_scale = {}
    if hasattr(dataset, 'sdf_metadata'):
        for scale, metadata in dataset.sdf_metadata.items():
            sdf_limits_by_scale[f'{scale:.2f}'] = metadata['sdf_limits'].detach().cpu().tolist()

    config_to_save = dict(config)
    config_to_save.update({
        'controlnet_arch_version': 1,
        'conditioning_mode': controlnet.conditioning_mode,
        'predict_epsilon': bool(config.get('predict_epsilon', False)),
        'sdf_in_channels': int(controlnet.sdf_in_channels),
        'sdf_channels_target_size': int(config.get('sdf_channels_target_size', getattr(dataset, 'sdf_channels_target_size', 0))),
        'spatial_pyramid_channels': list(getattr(controlnet, 'spatial_pyramid_channels', [])),
        'use_zero_gated_global_context': bool(getattr(controlnet, 'use_zero_gated_global_context', False)),
        'n_diffusion_steps': int(getattr(controlnet, 'n_diffusion_steps', config.get('n_diffusion_steps', 0))),
        'residual_timestep_gate_min': float(getattr(controlnet, 'residual_timestep_gate_min', 0.1)),
        'state_dim': int(dataset.state_dim),
        'n_support_points': int(dataset.n_support_points),
        'traj_pos_mins': dataset.traj_pos_mins.detach().cpu().tolist() if hasattr(dataset, 'traj_pos_mins') else None,
        'traj_pos_maxs': dataset.traj_pos_maxs.detach().cpu().tolist() if hasattr(dataset, 'traj_pos_maxs') else None,
        'sdf_limits_by_scale': sdf_limits_by_scale,
    })

    with open(os.path.join(results_dir, 'controlnet_config.yaml'), 'w') as f:
        yaml.dump(config_to_save, f, Dumper=yaml.Dumper)


def train_controlnet(
    # ControlNet model
    controlled_model,

    # Data
    train_dataloader,
    train_subset,
    val_dataloader=None,
    val_subset=None,

    # Training params
    epochs=100,
    lr=1e-4,
    max_train_steps=None,

    # Logging
    steps_til_summary=100,
    steps_til_checkpoint=5000,
    model_dir='logs',

    # Options
    clip_grad=True,
    clip_grad_max_norm=1.0,
    use_ema=True,
    ema_decay=0.995,
    step_start_ema=1000,
    update_ema_every=10,
    use_amp=False,

    # Misc
    debug=False,
    tensor_args=None,
):
    """
    Training loop for ControlNet.

    Similar to the main trainer but specifically handles ControlNet training
    where the base model is frozen and SDF grids provide conditioning.
    """
    if tensor_args is None:
        tensor_args = {'device': 'cuda', 'dtype': torch.float32}

    print(f'\n------- CONTROLNET TRAINING STARTED -------\n')

    # EMA model for ControlNet
    ema_controlnet = None
    if use_ema:
        ema = EMA(beta=ema_decay)
        ema_controlnet = copy.deepcopy(controlled_model.controlnet)

    # Optimizer - only optimize ControlNet parameters
    trainable_params = controlled_model.get_trainable_parameters()
    optimizer = torch.optim.Adam(trainable_params, lr=lr)
    total_steps = len(train_dataloader) * epochs if max_train_steps is None else int(max_train_steps)
    scheduler = CosineAnnealingLR(optimizer, T_max=total_steps, eta_min=lr / 10)

    n_trainable = sum(p.numel() for p in trainable_params)
    n_frozen = sum(p.numel() for p in controlled_model.diffusion_model.parameters())
    print(f"Trainable parameters (ControlNet): {n_trainable:,}")
    print(f"Frozen parameters (base model):    {n_frozen:,}")

    # AMP scaler
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    # Directories
    os.makedirs(model_dir, exist_ok=True)
    summaries_dir = os.path.join(model_dir, 'summaries')
    os.makedirs(summaries_dir, exist_ok=True)
    checkpoints_dir = os.path.join(model_dir, 'checkpoints')
    os.makedirs(checkpoints_dir, exist_ok=True)

    # Training loop
    train_steps_current = 0
    train_losses_l = []
    validation_losses_l = []
    best_val_loss = float('inf')

    # Save initial model
    save_controlnet_to_disk(controlled_model.controlnet, 0, 0, checkpoints_dir)

    with tqdm(total=total_steps, mininterval=1 if debug else 60) as pbar:
        for epoch in range(epochs):
            controlled_model.train()

            for step, train_batch_dict in enumerate(train_dataloader):
                if max_train_steps is not None and train_steps_current >= max_train_steps:
                    break

                # Move batch to device
                train_batch_dict = dict_to_device(train_batch_dict, tensor_args['device'])

                # Compute loss
                with torch.autocast(device_type='cuda', dtype=torch.float16, enabled=use_amp):
                    train_losses, train_losses_info = controlnet_loss_fn(
                        controlled_model,
                        train_batch_dict,
                        train_subset.dataset,
                    )

                train_loss_batch = sum(loss.mean() for loss in train_losses.values())

                # Logging
                if train_steps_current % steps_til_summary == 0:
                    train_losses_log = {k: to_numpy(v.mean()).item() for k, v in train_losses.items()}
                    diagnostics_log = controlled_model.residual_diagnostics(
                        train_batch_dict[f'{train_subset.dataset.field_key_traj}_normalized'],
                        train_batch_dict.get('hard_conds', {}),
                        train_batch_dict['sdf_grid'],
                        sdf_limits=train_batch_dict.get('sdf_limits'),
                        traj_pos_mins=train_batch_dict.get('traj_pos_mins'),
                        traj_pos_maxs=train_batch_dict.get('traj_pos_maxs'),
                    )
                    print(f"\n-----------------------------------------")
                    print(f"Step: {train_steps_current}, Epoch: {epoch}")
                    print(f"Training loss: {train_loss_batch:.6f}")
                    print(f"Losses: {train_losses_log}")
                    if diagnostics_log:
                        print(f"Diagnostics: {diagnostics_log}")

                    train_losses_l.append((train_steps_current, train_losses_log))

                    validation_losses_log = {}

                    # Validation
                    if val_dataloader is not None:
                        controlled_model.eval()
                        val_losses_total = []
                        with torch.no_grad():
                            for val_step, val_batch_dict in enumerate(val_dataloader):
                                val_batch_dict = dict_to_device(val_batch_dict, tensor_args['device'])
                                val_losses, _ = controlnet_loss_fn(
                                    controlled_model,
                                    val_batch_dict,
                                    val_subset.dataset,
                                )
                                val_losses_total.append(to_numpy(val_losses['controlnet_loss'].mean()))
                                if val_step >= 10:  # Limit validation steps
                                    break

                        val_loss_mean = np.mean(val_losses_total)
                        print(f"Validation loss: {val_loss_mean:.6f}")
                        validation_losses_log = {'val_loss': float(val_loss_mean)}
                        validation_losses_l.append((train_steps_current, validation_losses_log))

                        if val_loss_mean < best_val_loss:
                            best_val_loss = val_loss_mean
                            torch.save(
                                controlled_model.controlnet.state_dict(),
                                os.path.join(checkpoints_dir, 'controlnet_best_val_state_dict.pth')
                            )
                            if ema_controlnet is not None:
                                torch.save(
                                    ema_controlnet.state_dict(),
                                    os.path.join(checkpoints_dir, 'ema_controlnet_best_val_state_dict.pth')
                                )
                            print(f"New best val loss: {val_loss_mean:.6f} at step {train_steps_current}")

                        controlled_model.train()

                    wandb.log(
                        {
                            'train_loss': train_loss_batch.item(),
                            **validation_losses_log,
                            **diagnostics_log,
                        },
                        step=train_steps_current,
                    )

                # Optimization
                optimizer.zero_grad()
                scaler.scale(train_loss_batch).backward()

                if clip_grad:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=clip_grad_max_norm)

                scaler.step(optimizer)
                scaler.update()
                scheduler.step()

                # EMA update
                if ema_controlnet is not None:
                    if train_steps_current % update_ema_every == 0:
                        if train_steps_current < step_start_ema:
                            ema_controlnet.load_state_dict(controlled_model.controlnet.state_dict())
                        else:
                            ema.update_model_average(ema_controlnet, controlled_model.controlnet)

                # Checkpointing
                if steps_til_checkpoint is not None and train_steps_current % steps_til_checkpoint == 0:
                    save_controlnet_to_disk(
                        controlled_model.controlnet, epoch, train_steps_current, checkpoints_dir
                    )
                    if ema_controlnet is not None:
                        torch.save(
                            ema_controlnet.state_dict(),
                            os.path.join(checkpoints_dir, 'ema_controlnet_current_state_dict.pth')
                        )

                    # Save losses
                    np.save(os.path.join(checkpoints_dir, 'train_losses.npy'), train_losses_l)
                    np.save(os.path.join(checkpoints_dir, 'val_losses.npy'), validation_losses_l)

                pbar.update(1)
                train_steps_current += 1

            if max_train_steps is not None and train_steps_current >= max_train_steps:
                break

    # Final save
    save_controlnet_to_disk(controlled_model.controlnet, epochs, train_steps_current, checkpoints_dir)
    if ema_controlnet is not None:
        torch.save(
            ema_controlnet.state_dict(),
            os.path.join(checkpoints_dir, 'ema_controlnet_final_state_dict.pth')
        )

    print(f'\n------- CONTROLNET TRAINING FINISHED -------')

    return controlled_model


@single_experiment_yaml
def experiment(
    ########################################################################
    # Pretrained Model
    pretrained_model_dir: str = None,  # Path to pretrained model directory
    use_ema_model: bool = True,  # Whether to use EMA model

    ########################################################################
    # Dataset
    dataset_subdir: str = 'EnvConveyor2D-RobotPlanarDisk-multiscale',
    include_velocity: bool = True,
    sdf_cache_dir: str = None,
    sdf_channels_cache_dir: str = None,
    sdf_channels_target_size: int = 256,
    normalizer_dataset_subdir: str = None,

    ########################################################################
    # ControlNet
    sdf_encoder_hidden_dim: int = 256,  # MapSDFEncoder CNN hidden dimension
    sdf_in_channels: int = None,
    controlnet_conditioning_mode: str = 'spatial',
    use_zero_gated_global_context: bool = True,

    ########################################################################
    # Diffusion Model (must match pretrained)
    diffusion_model_class: str = 'GaussianDiffusionModel',
    variance_schedule: str = 'exponential',
    n_diffusion_steps: int = 25,
    predict_epsilon: bool = True,

    # Unet (must match pretrained)
    unet_input_dim: int = 32,
    unet_dim_mults_option: int = 1,  # 1 for EnvConveyor2D: (1,2,4,8)

    ########################################################################
    # Training parameters
    batch_size: int = 32,
    lr: float = 1e-4,
    num_train_steps: int = 100000,

    use_ema: bool = True,
    use_amp: bool = False,

    # Logging
    steps_til_summary: int = 100,
    steps_til_ckpt: int = 10000,

    ########################################################################
    device: str = 'cuda',
    debug: bool = True,

    ########################################################################
    # MANDATORY
    seed: int = 0,
    results_dir: str = 'logs_controlnet',

    ########################################################################
    # WandB
    wandb_mode: str = 'disabled',
    wandb_entity: str = 'scoreplan',
    wandb_project: str = 'mmd_controlnet',
    **kwargs
):
    """
    Main experiment function for training ControlNet.

    Target: EnvConveyor2D-RobotPlanarDisk
    Design: spatial SDF pyramid ControlNet by default; legacy global mode is optional.
    """
    fix_random_seed(seed)

    device = get_torch_device(device=device)
    tensor_args = {'device': device, 'dtype': torch.float32}

    # WandB is initialized by @single_experiment_yaml; only update config here.
    wandb.config.update(
        {
            'pretrained_model_dir': pretrained_model_dir,
            'sdf_cache_dir': sdf_cache_dir,
            'sdf_channels_cache_dir': sdf_channels_cache_dir,
            'sdf_channels_target_size': sdf_channels_target_size,
            'normalizer_dataset_subdir': normalizer_dataset_subdir,
            'sdf_encoder_hidden_dim': sdf_encoder_hidden_dim,
            'sdf_in_channels': sdf_in_channels,
            'controlnet_conditioning_mode': controlnet_conditioning_mode,
            'use_zero_gated_global_context': use_zero_gated_global_context,
            'lr': lr,
            'batch_size': batch_size,
            'unet_dim_mults_option': unet_dim_mults_option,
        },
        allow_val_change=True,
    )

    if controlnet_conditioning_mode == 'spatial' and sdf_channels_cache_dir is None:
        raise ValueError('Spatial ControlNet training requires sdf_channels_cache_dir with 2-channel SDF cache files.')
    if sdf_in_channels is None:
        sdf_in_channels = 2 if (sdf_channels_cache_dir is not None or controlnet_conditioning_mode == 'spatial') else 1
    if (sdf_channels_cache_dir is not None or controlnet_conditioning_mode == 'spatial') and sdf_in_channels != 2:
        raise ValueError(
            f'Expected sdf_in_channels=2 for [sdf_cur, delta_sdf] cache, got {sdf_in_channels}.'
        )
    if controlnet_conditioning_mode == 'legacy_global' and sdf_channels_cache_dir is None and sdf_in_channels != 1:
        raise ValueError(
            f'Expected sdf_in_channels=1 for legacy_global SDF cache, got {sdf_in_channels}.'
        )

    if pretrained_model_dir is None:
        raise ValueError("Must provide pretrained_model_dir for ControlNet training")

    pretrained_args_path = os.path.join(pretrained_model_dir, 'args.yaml')
    with open(pretrained_args_path, 'r') as f:
        pretrained_args = yaml.safe_load(f)
    if normalizer_dataset_subdir is None:
        normalizer_dataset_subdir = pretrained_args.get('dataset_subdir')
    if normalizer_dataset_subdir is None:
        raise ValueError(f'Could not resolve normalizer_dataset_subdir from {pretrained_args_path}')

    expected_matches = {
        'include_velocity': include_velocity,
        'diffusion_model_class': diffusion_model_class,
        'variance_schedule': variance_schedule,
        'n_diffusion_steps': n_diffusion_steps,
        'predict_epsilon': predict_epsilon,
        'unet_input_dim': unet_input_dim,
        'unet_dim_mults_option': unet_dim_mults_option,
    }
    for key, actual_value in expected_matches.items():
        expected_value = pretrained_args.get(key)
        if expected_value is not None and expected_value != actual_value:
            raise ValueError(
                f'ControlNet training arg {key}={actual_value} does not match pretrained base args.yaml '
                f'{key}={expected_value} at {pretrained_args_path}.'
            )

    normalizer_root = datasets.ControlNetTrajectoryDataset._resolve_dataset_root(normalizer_dataset_subdir)
    if not os.path.isdir(normalizer_root):
        raise FileNotFoundError(f'Normalizer dataset directory not found: {normalizer_root}')
    wandb.config.update(
        {
            'normalizer_dataset_subdir': normalizer_dataset_subdir,
            'sdf_in_channels': sdf_in_channels,
        },
        allow_val_change=True,
    )

    ########################################################################
    # Load Dataset
    ########################################################################
    # Build dataset
    print('\n---------------Loading data')
    print(f" Dataset directory: {dataset_subdir}")
    print(f' Normalizer dataset directory: {normalizer_dataset_subdir}')
    full_dataset = datasets.ControlNetTrajectoryDataset(
        dataset_subdir=dataset_subdir,
        sdf_cache_dir=sdf_cache_dir,
        sdf_channels_cache_dir=sdf_channels_cache_dir,
        sdf_channels_target_size=sdf_channels_target_size,
        normalizer_dataset_subdir=normalizer_dataset_subdir,
        include_velocity=include_velocity,
        tensor_args=tensor_args,
    )
    print(full_dataset)

    # Stratified val split: exactly floor(n_per_scale * 0.05) samples per scale
    val_set_size = 0.05
    train_subset, val_subset = stratified_split_by_scale(full_dataset, val_set_size=val_set_size, seed=seed)
    train_dataloader = DataLoader(train_subset, batch_size=batch_size, shuffle=True)
    val_dataloader = DataLoader(val_subset, batch_size=batch_size, shuffle=False)
    if len(train_dataloader) == 0:
        raise ValueError('Training dataloader is empty after stratified split; need at least one training batch.')

    os.makedirs(results_dir, exist_ok=True)
    torch.save(train_subset.indices, os.path.join(results_dir, 'train_subset_indices.pt'))
    torch.save(val_subset.indices, os.path.join(results_dir, 'val_subset_indices.pt'))

    dataset = full_dataset

    ########################################################################
    # Load Pretrained Model
    ########################################################################
    # Build model architecture (must match pretrained)
    diffusion_configs = dict(
        variance_schedule=variance_schedule,
        n_diffusion_steps=n_diffusion_steps,
        predict_epsilon=predict_epsilon,
    )

    unet_configs = dict(
        state_dim=dataset.state_dim,
        n_support_points=dataset.n_support_points,
        unet_input_dim=unet_input_dim,
        dim_mults=UNET_DIM_MULTS[unet_dim_mults_option],
    )

    diffusion_model = get_model(
        model_class=diffusion_model_class,
        model=TemporalUnet(**unet_configs),
        tensor_args=tensor_args,
        **diffusion_configs,
        **unet_configs
    )

    # Load pretrained weights
    model_filename = 'ema_model_current_state_dict.pth' if use_ema_model else 'model_current_state_dict.pth'
    model_path = os.path.join(pretrained_model_dir, 'checkpoints', model_filename)
    print(f"Loading pretrained model from: {model_path}")

    diffusion_model.load_state_dict(
        torch.load(model_path, map_location=tensor_args['device'])
    )
    diffusion_model.eval()

    ########################################################################
    # Create ControlNet
    ########################################################################
    print("Creating ControlNet adapter...")

    controlnet = MMDControlNet(
        base_model=diffusion_model.model,  # The TemporalUnet inside GaussianDiffusionModel
        cond_dim=32,  # Verified: matches all pretrained models
        sdf_encoder_hidden_dim=sdf_encoder_hidden_dim,
        sdf_in_channels=sdf_in_channels,
        conditioning_mode=controlnet_conditioning_mode,
        use_zero_gated_global_context=use_zero_gated_global_context,
        n_diffusion_steps=n_diffusion_steps,
    )
    controlnet = controlnet.to(device)

    # Wrap in ControlledDiffusionModel
    controlled_model = ControlledDiffusionModel(
        diffusion_model=diffusion_model,
        controlnet=controlnet,
    )
    controlled_model = controlled_model.to(device)

    save_controlnet_config(
        results_dir,
        controlnet,
        dataset,
        dict(
            pretrained_model_dir=pretrained_model_dir,
            dataset_subdir=dataset_subdir,
            normalizer_dataset_subdir=normalizer_dataset_subdir,
            sdf_cache_dir=sdf_cache_dir,
            sdf_channels_cache_dir=sdf_channels_cache_dir,
            sdf_channels_target_size=sdf_channels_target_size,
            sdf_encoder_hidden_dim=sdf_encoder_hidden_dim,
            use_ema_model=use_ema_model,
            diffusion_model_class=diffusion_model_class,
            variance_schedule=variance_schedule,
            n_diffusion_steps=n_diffusion_steps,
            predict_epsilon=predict_epsilon,
            unet_input_dim=unet_input_dim,
            unet_dim_mults_option=unet_dim_mults_option,
        ),
    )

    ########################################################################
    # Train ControlNet
    ########################################################################
    num_epochs = ceil(num_train_steps / len(train_dataloader))
    print(f'Target optimizer steps: {num_train_steps}')
    print(f'Training epochs to cover target steps: {num_epochs}')

    train_controlnet(
        controlled_model=controlled_model,
        train_dataloader=train_dataloader,
        train_subset=train_subset,
        val_dataloader=val_dataloader,
        val_subset=val_subset,
        epochs=num_epochs,
        lr=lr,
        max_train_steps=num_train_steps,
        steps_til_summary=steps_til_summary,
        steps_til_checkpoint=steps_til_ckpt,
        model_dir=results_dir,
        use_ema=use_ema,
        use_amp=use_amp,
        debug=debug,
        tensor_args=tensor_args,
    )

if __name__ == '__main__':
    run_experiment(experiment)
