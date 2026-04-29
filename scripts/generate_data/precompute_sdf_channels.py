"""
Pre-compute 2-channel SDF maps for ControlNet conditioning.

Representation contract (version=1):
    channels[0] = sdf_cur
    channels[1] = delta_sdf = sdf_cur - sdf_ref

where sdf_ref is sampled once from the canonical reference environment:
    EnvConveyor2D(scale=1.0)

Phase A choices are intentionally simple:
    - no tau
    - no truncation
    - no robot-margin subtraction
    - no resizing

Maps are sampled analytically on an exact target grid using
precompute_sdf_obj_fixed=False.
"""
import argparse
import os
import time

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch_robotics.environments as environments

from mmd.models.helpers.sdf_channels import sample_sdf_on_grid, build_raw_sdf_channels


def channel_stats(channels):
    stats = []
    for idx in range(channels.shape[0]):
        c = channels[idx]
        stats.append(dict(
            min=float(c.min().item()),
            max=float(c.max().item()),
            mean=float(c.mean().item()),
            std=float(c.std().item()),
        ))
    return stats


def save_visualization(channels, limits, scale, output_dir):
    os.makedirs(output_dir, exist_ok=True)

    ch0 = channels[0].detach().cpu().numpy()
    ch1 = channels[1].detach().cpu().numpy()
    limits_np = limits.detach().cpu().numpy()
    x0, x1 = limits_np[0][0], limits_np[1][0]
    y0, y1 = limits_np[0][1], limits_np[1][1]

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)

    im0 = axes[0].imshow(ch0, origin='lower', extent=(x0, x1, y0, y1), cmap='viridis', aspect='equal')
    axes[0].contour(ch0, levels=[0.0], colors='white', linewidths=1.5, origin='lower', extent=(x0, x1, y0, y1))
    axes[0].set_title(f'sdf_cur (scale={scale:.2f})')
    axes[0].set_xlabel('x')
    axes[0].set_ylabel('y')
    fig.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.04)

    max_abs = max(float(np.max(np.abs(ch1))), 1e-8)
    im1 = axes[1].imshow(
        ch1,
        origin='lower',
        extent=(x0, x1, y0, y1),
        cmap='coolwarm',
        vmin=-max_abs,
        vmax=max_abs,
        aspect='equal',
    )
    axes[1].contour(ch1, levels=[0.0], colors='black', linewidths=1.2, origin='lower', extent=(x0, x1, y0, y1))
    axes[1].set_title(f'delta_sdf = sdf_cur - sdf_ref (scale={scale:.2f})')
    axes[1].set_xlabel('x')
    axes[1].set_ylabel('y')
    fig.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)

    save_path = os.path.join(output_dir, f'sdf_channels_scale_{scale:.2f}.png')
    fig.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f'  visualization saved: {save_path}')


def precompute_sdf_channels(
    env_id,
    reference_scale,
    scales,
    output_dir,
    target_size,
    tensor_args,
    visualize_scales=None,
    delta_zero_tol=1e-6,
):
    os.makedirs(output_dir, exist_ok=True)

    env_class = getattr(environments, env_id)

    print(f'Pre-computing SDF channels for {env_id}')
    print(f'  Reference scale: {reference_scale:.2f}')
    print(f'  Target size: {target_size}x{target_size}')
    print(f'  Num scales: {len(scales)} [{scales[0]:.2f}, {scales[-1]:.2f}]')
    print(f'  Output: {output_dir}')
    print('  Channel order: [sdf_cur, delta_sdf]')
    print('  Version: 1')
    print()

    # Reference SDF sampled once and reused.
    env_ref = env_class(
        scale=reference_scale,
        precompute_sdf_obj_fixed=False,
        tensor_args=tensor_args,
    )
    sdf_ref = sample_sdf_on_grid(env_ref, target_size=target_size).detach()
    limits = env_ref.limits.detach().cpu()

    total_start = time.time()
    for i, scale in enumerate(scales):
        step_start = time.time()
        print(f'[{i + 1}/{len(scales)}] scale={scale:.2f} ... ', end='', flush=True)

        env_cur = env_class(
            scale=scale,
            precompute_sdf_obj_fixed=False,
            tensor_args=tensor_args,
        )
        sdf_cur = sample_sdf_on_grid(env_cur, target_size=target_size).detach()
        channels = build_raw_sdf_channels(sdf_cur=sdf_cur, sdf_ref=sdf_ref).float()

        if channels.shape != (2, target_size, target_size):
            raise RuntimeError(
                f'Unexpected channel shape for scale {scale:.2f}: {tuple(channels.shape)}'
            )

        # Strong sanity check at reference scale.
        if round(scale, 2) == round(reference_scale, 2):
            delta_max_abs = float(channels[1].abs().max().item())
            if delta_max_abs > delta_zero_tol:
                raise RuntimeError(
                    f'Delta channel at reference scale is not near zero: '
                    f'max_abs={delta_max_abs:.3e} > tol={delta_zero_tol:.3e}'
                )

        save_path = os.path.join(output_dir, f'sdf_channels_scale_{scale:.2f}.pt')
        torch.save(
            {
                'channels': channels.cpu(),
                'scale': float(scale),
                'target_size': int(target_size),
                'limits': limits,
                'reference_env_id': env_id,
                'reference_scale': float(reference_scale),
                'channel_order': ['sdf_cur', 'delta_sdf'],
                'version': 1,
            },
            save_path,
        )

        stats = channel_stats(channels)
        elapsed = time.time() - step_start
        print(
            f"saved ({elapsed:.2f}s) | "
            f"ch0[min={stats[0]['min']:.4f}, max={stats[0]['max']:.4f}, mean={stats[0]['mean']:.4f}, std={stats[0]['std']:.4f}] | "
            f"ch1[min={stats[1]['min']:.4f}, max={stats[1]['max']:.4f}, mean={stats[1]['mean']:.4f}, std={stats[1]['std']:.4f}]"
        )

        if visualize_scales is not None and round(scale, 2) in visualize_scales:
            vis_dir = os.path.join(output_dir, 'visualizations')
            save_visualization(channels=channels, limits=env_cur.limits, scale=scale, output_dir=vis_dir)

    total_elapsed = time.time() - total_start
    print(f'\nDone. Saved {len(scales)} channel maps ({total_elapsed:.1f}s total).')


def parse_args():
    parser = argparse.ArgumentParser(
        description='Pre-compute raw 2-channel SDF maps [sdf_cur, sdf_cur - sdf_ref].'
    )
    parser.add_argument('--env_id', type=str, default='EnvConveyor2D')
    parser.add_argument('--reference_scale', type=float, default=1.0)
    parser.add_argument('--scales', nargs='+', type=float, default=None)
    parser.add_argument('--scale_min', type=float, default=1.0)
    parser.add_argument('--scale_max', type=float, default=1.5)
    parser.add_argument('--scale_step', type=float, default=0.01)
    parser.add_argument('--target_size', type=int, default=256)
    parser.add_argument('--output_dir', type=str, default=None)
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument(
        '--visualize_scales',
        nargs='+',
        type=float,
        default=None,
        help='Optional scales to visualize (e.g. --visualize_scales 1.0 1.2 1.5).',
    )
    return parser.parse_args()


if __name__ == '__main__':
    args = parse_args()

    if args.scales is not None:
        scales = sorted(set(round(s, 2) for s in args.scales))
    else:
        scales = np.arange(args.scale_min, args.scale_max + 1e-9, args.scale_step)
        scales = sorted(set(round(float(s), 2) for s in scales))

    if len(scales) == 0:
        raise ValueError('No scales specified.')

    if args.output_dir is None:
        output_dir = os.path.join(
            'data_trained_models',
            f'{args.env_id}-RobotPlanarDisk',
            'controlnet',
            f'sdf_channels_cache_2ch_{args.target_size}',
        )
    else:
        output_dir = args.output_dir

    tensor_args = {'device': args.device, 'dtype': torch.float32}
    visualize_scales = None
    if args.visualize_scales is not None:
        visualize_scales = set(round(float(s), 2) for s in args.visualize_scales)

    precompute_sdf_channels(
        env_id=args.env_id,
        reference_scale=round(float(args.reference_scale), 2),
        scales=scales,
        output_dir=output_dir,
        target_size=args.target_size,
        tensor_args=tensor_args,
        visualize_scales=visualize_scales,
    )
