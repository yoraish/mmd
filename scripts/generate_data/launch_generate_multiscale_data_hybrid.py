import os
import socket

from experiment_launcher import Launcher

########################################################################################################################
# EXPERIMENT PARAMETERS SETUP
# Identical knobs to launch_generate_trajectories.py, plus a `scales` list.
# num_contexts: number of start/goal pairs PER SCALE (one experiment per (seed, scale)).
# num_trajectories_per_context: number of trajectories per (seed, scale).

env_id: str = 'EnvConveyor2D'
robot_id: str = 'RobotPlanarDisk'

scales = [1.0, 1.1, 1.2, 1.3, 1.4, 1.5]

num_contexts = 500
num_trajectories_per_context = 20
threshold_start_goal_pos: float = 0.5
is_start_goal_near_limits: bool = False
obstacle_cutoff_margin: float = 0.05

########################################################################################################################
# LAUNCHER

hostname = socket.gethostname()

LOCAL = True  # Force local execution
TEST = False
USE_CUDA = True if os.getenv('CUDA_VISIBLE_DEVICES') is not None else False

N_SEEDS = num_contexts

N_EXPS_IN_PARALLEL = 6 if not USE_CUDA else 1

N_CORES = 8
MEMORY_SINGLE_JOB = 12000
MEMORY_PER_CORE = N_EXPS_IN_PARALLEL * MEMORY_SINGLE_JOB // N_CORES
PARTITION = 'gpu' if USE_CUDA else 'amd3,amd2,amd'
GRES = 'gpu:1' if USE_CUDA else None
CONDA_ENV = 'mmd'

exp_name = 'generate_multiscale_data_hybrid'

os.environ["HDF5_USE_FILE_LOCKING"] = "FALSE"

launcher = Launcher(
    exp_name=exp_name,
    exp_file='generate_multiscale_data_hybrid',  # matches scripts/generate_data/generate_multiscale_data_hybrid.py
    n_seeds=N_SEEDS,
    n_exps_in_parallel=N_EXPS_IN_PARALLEL,
    n_cores=N_CORES,
    memory_per_core=MEMORY_PER_CORE,
    days=0,
    hours=7,
    minutes=59,
    seconds=0,
    partition=PARTITION,
    conda_env=CONDA_ENV,
    gres=GRES,
    use_timestamp=True,
)


########################################################################################################################
# RUN

for scale in scales:
    launcher.add_experiment(
        env_id__=env_id,
        robot_id__=robot_id,
        scale__=scale,

        num_trajectories=num_trajectories_per_context,

        threshold_start_goal_pos=threshold_start_goal_pos,
        obstacle_cutoff_margin=obstacle_cutoff_margin,
        is_start_goal_near_limits=is_start_goal_near_limits,

        device='cuda' if USE_CUDA else 'cpu',

        debug=False,
    )

launcher.run(LOCAL, TEST)
