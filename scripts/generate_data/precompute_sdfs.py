"""
Pre-compute and save SDF grids for scaled environments.

Generates SDF grids using the existing GridMapSDF pipeline:
    EnvConveyor2D(scale=X) -> GridMapSDF auto-computes -> save sdf_tensor

The SDF is computed at native resolution (400x400 for cell_size=0.005)
and saved to disk. Resizing to 64x64 for the neural network is done
at training time by resize_sdf() in map_encoder.py.

Data strategy (decided during design review):
    - SDF cache: Dense at 0.01 increments (51 SDFs) — cheap to compute
    - Trajectory data: Coarser at 6 discrete scales (1.0-1.5, step 0.1)
    - Training: Sample scale uniformly from [1.0, 1.5], snap SDF to nearest 0.01
    This separates SDF resolution (dense, cheap) from trajectory resolution
    (coarse, expensive to generate).

Usage:
    # Default: EnvConveyor2D, 51 SDFs at 0.01 increments from 1.0 to 1.5
    python precompute_sdfs.py

    # Explicit scale list (e.g., just the 6 training scales)
    python precompute_sdfs.py --scales 1.0 1.1 1.2 1.3 1.4 1.5

    # Custom range
    python precompute_sdfs.py --scale_min 1.0 --scale_max 1.5 --scale_step 0.05

    # Different environment
    python precompute_sdfs.py --env_id EnvHighways2D

    # Custom output directory
    python precompute_sdfs.py --output_dir /path/to/output

Output:
    data_trained_models/{env_id}-RobotPlanarDisk/controlnet/sdf_cache/
        sdf_scale_1.00.pt
        sdf_scale_1.01.pt
        ...
        sdf_scale_1.50.pt

    Each .pt file contains:
        {
            'sdf': torch.Tensor [H, W],       # SDF values (e.g. [400, 400])
            'scale': float,                     # Scale factor used
            'cell_size': float,                 # Grid cell size (e.g. 0.005)
            'grid_shape': tuple,                # (H, W)
            'env_limits': torch.Tensor [2, 2],  # Workspace limits [[-1,-1],[1,1]]
        }
"""
import argparse
import os
import time

import numpy as np
import torch
import torch_robotics.environments as environments


def precompute_sdfs(env_id, scales, output_dir, sdf_cell_size, tensor_args):
    """
    Pre-compute and save SDF grids for all specified scales of an environment.

    Args:
        env_id: Environment class name (e.g. 'EnvConveyor2D')
        scales: List of scale values to compute SDFs for
        output_dir: Directory to save .pt files
        sdf_cell_size: SDF grid cell size (0.005 -> 400x400 grid)
        tensor_args: {'device': ..., 'dtype': ...}
    """
    os.makedirs(output_dir, exist_ok=True)

    # Get environment class by name
    env_class = getattr(environments, env_id)

    print(f"Pre-computing SDFs for {env_id}")
    print(f"  Scales: {len(scales)} values from {scales[0]:.2f} to {scales[-1]:.2f}")
    print(f"  Cell size: {sdf_cell_size} (grid ~{int(2.0 / sdf_cell_size)}x{int(2.0 / sdf_cell_size)})")
    print(f"  Output: {output_dir}")
    print()

    total_start = time.time()

    for i, scale in enumerate(scales):
        step_start = time.time()
        print(f"[{i + 1}/{len(scales)}] scale={scale:.2f} ... ", end="", flush=True)

        # Instantiate environment — SDF computed automatically via
        # EnvBase.__init__ -> GridMapSDF.precompute_sdf()
        env = env_class(
            scale=scale,
            precompute_sdf_obj_fixed=True,
            sdf_cell_size=sdf_cell_size,
            tensor_args=tensor_args,
        )

        # Extract SDF tensor
        sdf_tensor = env.grid_map_sdf_obj_fixed.sdf_tensor  # [H, W]

        # Save to disk (CPU tensors for portability)
        save_path = os.path.join(output_dir, f'sdf_scale_{scale:.2f}.pt')
        torch.save({
            'sdf': sdf_tensor.cpu(),
            'scale': scale,
            'cell_size': sdf_cell_size,
            'grid_shape': tuple(sdf_tensor.shape),
            'env_limits': env.limits.cpu(),
        }, save_path)

        elapsed = time.time() - step_start
        print(f"shape={list(sdf_tensor.shape)}  ({elapsed:.1f}s)")

        # Free GPU memory between scales
        del env
        torch.cuda.empty_cache()

    total_elapsed = time.time() - total_start
    print(f"\nDone. {len(scales)} SDFs saved to {output_dir} ({total_elapsed:.1f}s total)")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Pre-compute SDF grids for scaled environments."
    )
    parser.add_argument(
        '--env_id', type=str, default='EnvConveyor2D',
        help='Environment class name (default: EnvConveyor2D)'
    )
    parser.add_argument(
        '--scales', nargs='+', type=float, default=None,
        help='Explicit list of scale values (e.g. --scales 1.0 1.1 1.2)'
    )
    parser.add_argument(
        '--scale_min', type=float, default=1.0,
        help='Minimum scale for range mode (default: 1.0)'
    )
    parser.add_argument(
        '--scale_max', type=float, default=1.5,
        help='Maximum scale for range mode (default: 1.5)'
    )
    parser.add_argument(
        '--scale_step', type=float, default=0.01,
        help='Scale step for range mode (default: 0.01 -> 51 SDFs)'
    )
    parser.add_argument(
        '--output_dir', type=str, default=None,
        help='Output directory (default: data_trained_models/{env_id}-RobotPlanarDisk/controlnet/sdf_cache)'
    )
    parser.add_argument(
        '--sdf_cell_size', type=float, default=0.005,
        help='SDF grid cell size (default: 0.005 -> 400x400 grid)'
    )
    parser.add_argument(
        '--device', type=str, default='cuda',
        help='Compute device (default: cuda)'
    )
    return parser.parse_args()


if __name__ == '__main__':
    args = parse_args()

    # Build scales list
    if args.scales is not None:
        scales = sorted(args.scales)
    else:
        # Range mode: generate dense grid at scale_step increments
        scales = np.arange(args.scale_min, args.scale_max + 1e-9, args.scale_step)
        scales = sorted(set(round(s, 2) for s in scales))

    # Default output directory
    if args.output_dir is None:
        output_dir = os.path.join(
            'data_trained_models',
            f'{args.env_id}-RobotPlanarDisk',
            'controlnet', 'sdf_cache'
        )
    else:
        output_dir = args.output_dir

    tensor_args = {'device': args.device, 'dtype': torch.float32}

    precompute_sdfs(args.env_id, scales, output_dir, args.sdf_cell_size, tensor_args)
