import argparse
import shlex
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent / 'gpu_scripts'
DEFAULT_ENV_ID = 'EnvConveyor2D'
DEFAULT_ROBOT_ID = 'RobotPlanarDisk'
DEFAULT_NUM_TRAJECTORIES_PER_CONTEXT = 10
DEFAULT_THRESHOLD_START_GOAL_POS = 0.5
DEFAULT_IS_START_GOAL_NEAR_LIMITS = False
DEFAULT_OBSTACLE_CUTOFF_MARGIN = 0.05
DEFAULT_CONDA_ENV = 'mmd'
DEFAULT_TMUX_SCRIPT_NAME = 'launch_multiscale_generation_tmux.sh'
DEFAULT_MANIFEST_NAME = 'multiscale_generation_manifest.txt'


def build_default_scale_specs():
    return [
        {'scale': 1.0, 'gpu_id': 0, 'target': 200},
        {'scale': 1.1, 'gpu_id': 1, 'target': 200},
        {'scale': 1.2, 'gpu_id': 2, 'target': 200},
        {'scale': 1.3, 'gpu_id': 3, 'target': 300},
        {'scale': 1.4, 'gpu_id': 4, 'target': 400},
        {'scale': 1.5, 'gpu_id': 5, 'target': 500},
    ]


def _shell_join(parts):
    return ' '.join(shlex.quote(str(part)) for part in parts)


def build_worker_script_body(
    env_id,
    robot_id,
    scale,
    gpu_id,
    target,
    num_trajectories_per_context,
    threshold_start_goal_pos,
    obstacle_cutoff_margin,
    is_start_goal_near_limits,
    conda_env,
    repo_root,
):
    scale_dir = f'data_trajectories/{env_id}-{robot_id}-multiscale-hybrid/scale_{scale:.2f}'
    generator_command = [
        'python', '-u', 'scripts/generate_data/generate_trajectories.py',
        '--env_id', env_id,
        '--robot_id', robot_id,
        '--scale', scale,
        '--num_trajectories', num_trajectories_per_context,
        '--threshold_start_goal_pos', threshold_start_goal_pos,
        '--obstacle_cutoff_margin', obstacle_cutoff_margin,
        '--device', 'cuda',
        '--debug', 'False',
    ]
    if is_start_goal_near_limits:
        generator_command.extend(['--is_start_goal_near_limits', 'True'])

    count_command = "import glob, os, torch; files=glob.glob(os.path.join('" + scale_dir + "', '*', 'trajs-free.pt')); print(sum(len(torch.load(path, map_location='cpu')) for path in files))"
    seed_command = "import os; base='" + scale_dir + "'; seed=0; " \
        "\nwhile os.path.exists(os.path.join(base, str(seed), 'metadata.yaml')): seed += 1\nprint(seed)"

    lines = [
        '#!/bin/bash',
        'set -euo pipefail',
        f'export CUDA_VISIBLE_DEVICES={gpu_id}',
        'export PYTHONUNBUFFERED=1',
        f'TARGET_QUOTA={target}',
        f'SCALE_DIR={shlex.quote(scale_dir)}',
        'if command -v conda >/dev/null 2>&1; then',
        '  eval "$(conda shell.bash hook)"',
        'else',
        "  echo 'conda command not found in PATH.'",
        '  exit 1',
        'fi',
        f'conda activate {shlex.quote(conda_env)}',
        f'cd {shlex.quote(str(repo_root))}',
        '',
        'while true; do',
        f'  CURRENT_TOTAL=$(python -c {shlex.quote(count_command)})',
        '  echo "Scale ${SCALE_DIR} free trajectories: ${CURRENT_TOTAL}/${TARGET_QUOTA}"',
        '  if [ "${CURRENT_TOTAL}" -ge "${TARGET_QUOTA}" ]; then',
        '    echo "Quota reached for ${SCALE_DIR}."',
        '    break',
        '  fi',
        f'  NEXT_SEED=$(python -c {shlex.quote(seed_command)})',
        '  echo "Launching next seed: ${NEXT_SEED}"',
        f'  {_shell_join(generator_command)} --seed "${{NEXT_SEED}}" --results_dir generate_multiscale_data_hybrid',
        'done',
        '',
    ]
    return '\n'.join(lines) + '\n'


def build_tmux_script(worker_paths):
    lines = [
        '#!/bin/bash',
        'set -euo pipefail',
        '',
    ]

    for worker_path in worker_paths:
        session_name = worker_path.stem
        quoted_session_name = shlex.quote(session_name)
        quoted_worker_path = shlex.quote(str(worker_path))
        tmux_command = f'bash {quoted_worker_path}; exec bash'
        lines.extend([
            f'if tmux has-session -t {quoted_session_name} 2>/dev/null; then',
            f"  echo 'tmux session already exists: {session_name}'",
            '  exit 1',
            'fi',
            f'tmux new-session -d -s {quoted_session_name} {shlex.quote(tmux_command)}',
            f"echo 'Started worker in tmux session: {session_name}'",
            '',
        ])

    lines.extend([
        "echo 'All workers launched.'",
        "echo 'Monitor with: tmux ls'",
    ])
    return '\n'.join(lines) + '\n'


def build_manifest(scale_specs, worker_paths, dataset_name):
    lines = [
        'MULTISCALE GENERATION MANIFEST',
        '=' * 80,
        f'Dataset: {dataset_name}',
        '',
        'Workers:',
    ]
    for scale_spec, worker_path in zip(scale_specs, worker_paths):
        lines.append(
            f"- scale={scale_spec['scale']:.2f}, gpu={scale_spec['gpu_id']}, target={scale_spec['target']}, script={worker_path}"
        )
    return '\n'.join(lines) + '\n'


def _write_file(path, content, executable=False):
    path.write_text(content)
    if executable:
        path.chmod(0o755)


def generate_launch_artifacts(
    output_dir,
    env_id,
    robot_id,
    num_trajectories_per_context,
    threshold_start_goal_pos,
    obstacle_cutoff_margin,
    is_start_goal_near_limits,
    conda_env,
    repo_root=REPO_ROOT,
    scale_specs=None,
):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    scale_specs = list(build_default_scale_specs() if scale_specs is None else scale_specs)

    worker_paths = []
    for scale_spec in scale_specs:
        scale = scale_spec['scale']
        worker_path = output_dir / f'generate_multiscale_scale_{scale:.2f}_gpu{scale_spec["gpu_id"]}.sh'
        worker_body = build_worker_script_body(
            env_id=env_id,
            robot_id=robot_id,
            scale=scale,
            gpu_id=scale_spec['gpu_id'],
            target=scale_spec['target'],
            num_trajectories_per_context=num_trajectories_per_context,
            threshold_start_goal_pos=threshold_start_goal_pos,
            obstacle_cutoff_margin=obstacle_cutoff_margin,
            is_start_goal_near_limits=is_start_goal_near_limits,
            conda_env=conda_env,
            repo_root=repo_root,
        )
        _write_file(worker_path, worker_body, executable=True)
        worker_paths.append(worker_path)

    tmux_path = output_dir / DEFAULT_TMUX_SCRIPT_NAME
    _write_file(tmux_path, build_tmux_script(worker_paths), executable=True)

    dataset_name = f'{env_id}-{robot_id}-multiscale-hybrid'
    manifest_path = output_dir / DEFAULT_MANIFEST_NAME
    _write_file(manifest_path, build_manifest(scale_specs, worker_paths, dataset_name), executable=False)

    return manifest_path, worker_paths, tmux_path


def parse_args():
    parser = argparse.ArgumentParser(
        description='Generate GPU worker scripts for adaptive multiscale trajectory generation.'
    )
    parser.add_argument('--output_dir', type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument('--env_id', default=DEFAULT_ENV_ID)
    parser.add_argument('--robot_id', default=DEFAULT_ROBOT_ID)
    parser.add_argument('--num_trajectories_per_context', type=int, default=DEFAULT_NUM_TRAJECTORIES_PER_CONTEXT)
    parser.add_argument('--threshold_start_goal_pos', type=float, default=DEFAULT_THRESHOLD_START_GOAL_POS)
    parser.add_argument('--obstacle_cutoff_margin', type=float, default=DEFAULT_OBSTACLE_CUTOFF_MARGIN)
    parser.add_argument('--is_start_goal_near_limits', action='store_true', default=DEFAULT_IS_START_GOAL_NEAR_LIMITS)
    parser.add_argument('--conda_env', default=DEFAULT_CONDA_ENV)
    return parser.parse_args()


def main():
    args = parse_args()
    manifest_path, worker_paths, tmux_path = generate_launch_artifacts(
        output_dir=args.output_dir,
        env_id=args.env_id,
        robot_id=args.robot_id,
        num_trajectories_per_context=args.num_trajectories_per_context,
        threshold_start_goal_pos=args.threshold_start_goal_pos,
        obstacle_cutoff_margin=args.obstacle_cutoff_margin,
        is_start_goal_near_limits=args.is_start_goal_near_limits,
        conda_env=args.conda_env,
    )
    print('Generated scripts:')
    for worker_path in worker_paths:
        print(f'  {worker_path}')
    print(f'  {tmux_path}')
    print(f'  {manifest_path}')


if __name__ == '__main__':
    main()
