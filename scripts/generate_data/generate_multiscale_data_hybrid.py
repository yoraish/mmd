"""
Multi-scale hybrid-planner trajectory generation as an experiment_launcher experiment.

One experiment = one (seed, scale) pair. Hyperparameters and saved artifacts are
identical to scripts/generate_data/generate_trajectories.py; only the environment
scale differs per experiment.

Outputs land at:
    data_trajectories/<env_id>-<robot_id>-multiscale-hybrid/scale_X.XX/<seed>/

Successful contexts include `trajs-free.pt`; failed or zero-free contexts omit it.

This layout is what ControlNetTrajectoryDataset.load_trajectories() expects.
"""
import os
import time
from pathlib import Path

import torch
import yaml

from experiment_launcher import single_experiment_yaml, run_experiment
from experiment_launcher.utils import fix_random_seed

from scripts.generate_data.generate_trajectories import generate_collision_free_trajectories


BASE = Path(__file__).resolve().parents[2]


@single_experiment_yaml
def experiment(
    env_id: str = 'EnvConveyor2D',
    robot_id: str = 'RobotPlanarDisk',

    scale: float = 1.0,

    n_support_points: int = 64,
    duration: float = 5.0,

    threshold_start_goal_pos: float = 0.5,
    is_start_goal_near_limits: bool = False,
    obstacle_cutoff_margin: float = 0.05,

    num_trajectories: int = 20,

    device: str = 'cuda',

    debug: bool = False,

    # MANDATORY (experiment_launcher contract)
    seed: int = int(time.time()),
    results_dir: str = "data",

    **kwargs,
):
    """One (seed, scale) data-generation run. Mirrors generate_trajectories.experiment exactly,
    but writes outputs to a ControlNet-ready directory tree and threads `scale` into the env."""
    if debug:
        fix_random_seed(seed)

    # Custom on-disk layout (ignores launcher-provided `results_dir`).
    dataset_name = f"{env_id}-{robot_id}-multiscale-hybrid"
    scale_seed_dir = BASE / "data_trajectories" / dataset_name / f"scale_{scale:.2f}" / str(seed)
    scale_seed_dir.mkdir(parents=True, exist_ok=True)
    save_dir = str(scale_seed_dir)

    print(f'\n\n-------------------- Generating data --------------------')
    print(f'Seed:  {seed}')
    print(f'Env:   {env_id} (scale={scale:.2f})')
    print(f'Robot: {robot_id}')
    print(f'num_trajectories: {num_trajectories}')
    print(f'save_dir: {save_dir}')

    tensor_args = {'device': device, 'dtype': torch.float32}

    metadata = {
        'env_id': env_id,
        'robot_id': robot_id,
        'num_trajectories': num_trajectories,
        'scale': float(scale),
        'seed': int(seed),
    }
    with open(os.path.join(save_dir, 'metadata.yaml'), 'w') as f:
        yaml.dump(metadata, f, Dumper=yaml.Dumper)

    args_data = {
        'threshold_start_goal_pos': float(threshold_start_goal_pos),
        'obstacle_cutoff_margin': float(obstacle_cutoff_margin),
        'env_scale': float(scale),
        'seed': int(seed),
    }
    with open(os.path.join(save_dir, 'args.yaml'), 'w') as f:
        yaml.dump(args_data, f, Dumper=yaml.Dumper)

    generation_result = generate_collision_free_trajectories(
        env_id,
        robot_id,
        num_trajectories,
        save_dir,
        threshold_start_goal_pos=threshold_start_goal_pos,
        obstacle_cutoff_margin=obstacle_cutoff_margin,
        n_support_points=n_support_points,
        duration=duration,
        is_start_goal_near_limits=is_start_goal_near_limits,
        tensor_args=tensor_args,
        debug=debug,
        env_kwargs={'scale': scale},
    )

    metadata.update(
        status=generation_result['status'],
        num_trajectories_generated=generation_result['num_trajectories_coll'] + generation_result['num_trajectories_free'],
        num_trajectories_generated_coll=generation_result['num_trajectories_coll'],
        num_trajectories_generated_free=generation_result['num_trajectories_free'],
    )
    with open(os.path.join(save_dir, 'metadata.yaml'), 'w') as f:
        yaml.dump(metadata, f, Dumper=yaml.Dumper)


if __name__ == '__main__':
    run_experiment(experiment)
