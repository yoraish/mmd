import tempfile
import unittest
from pathlib import Path

import scripts.generate_data.launch_generate_multiscale_data_hybrid as launch_generate_multiscale_data_hybrid


class LaunchGenerateMultiscaleDataHybridTests(unittest.TestCase):
    def test_default_scale_specs_match_required_gpu_quota_mapping(self):
        specs = launch_generate_multiscale_data_hybrid.build_default_scale_specs()

        self.assertEqual(
            specs,
            [
                {'scale': 1.0, 'gpu_id': 0, 'target': 200},
                {'scale': 1.1, 'gpu_id': 1, 'target': 200},
                {'scale': 1.2, 'gpu_id': 2, 'target': 200},
                {'scale': 1.3, 'gpu_id': 3, 'target': 300},
                {'scale': 1.4, 'gpu_id': 4, 'target': 400},
                {'scale': 1.5, 'gpu_id': 5, 'target': 500},
            ],
        )

    def test_build_worker_script_body_contains_quota_loop_and_generator_command(self):
        body = launch_generate_multiscale_data_hybrid.build_worker_script_body(
            env_id='EnvConveyor2D',
            robot_id='RobotPlanarDisk',
            scale=1.4,
            gpu_id=4,
            target=400,
            num_trajectories_per_context=10,
            threshold_start_goal_pos=0.5,
            obstacle_cutoff_margin=0.05,
            is_start_goal_near_limits=False,
            conda_env='mmd',
            repo_root='/repo',
        )

        self.assertIn('export CUDA_VISIBLE_DEVICES=4', body)
        self.assertIn('while true; do', body)
        self.assertIn('trajs-free.pt', body)
        self.assertIn('python -u scripts/generate_data/generate_trajectories.py', body)
        self.assertIn('--scale 1.4', body)
        self.assertIn('--num_trajectories 10', body)
        self.assertIn('TARGET_QUOTA=400', body)

    def test_generate_scripts_writes_six_workers_manifest_and_tmux_launcher(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            output_dir = Path(tmpdir)

            manifest_path, worker_paths, tmux_path = launch_generate_multiscale_data_hybrid.generate_launch_artifacts(
                output_dir=output_dir,
                env_id='EnvConveyor2D',
                robot_id='RobotPlanarDisk',
                num_trajectories_per_context=10,
                threshold_start_goal_pos=0.5,
                obstacle_cutoff_margin=0.05,
                is_start_goal_near_limits=False,
                conda_env='mmd',
            )

            self.assertEqual(len(worker_paths), 6)
            self.assertTrue(manifest_path.exists())
            self.assertTrue(tmux_path.exists())


if __name__ == '__main__':
    unittest.main()
