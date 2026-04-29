import pickle
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch
import yaml

import scripts.generate_data.generate_trajectories as generate_trajectories


class GenerateTrajectoriesExperimentTests(unittest.TestCase):
    def test_experiment_uses_multiscale_layout_and_started_metadata(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            launcher_results_dir = Path(tmpdir) / "generate_multiscale_data_hybrid" / "seed_dir"
            launcher_results_dir.mkdir(parents=True)
            observed = {}

            class FakeEnv:
                def __init__(self, tensor_args=None, scale=1.0, **kwargs):
                    pass

            def fake_generate(env_id, robot_id, num_trajectories, results_dir, **kwargs):
                metadata_path = Path(results_dir) / "metadata.yaml"
                args_path = Path(results_dir) / "args.yaml"
                observed["results_dir"] = Path(results_dir)
                observed["metadata"] = yaml.safe_load(metadata_path.read_text())
                observed["args"] = yaml.safe_load(args_path.read_text())
                observed["env_kwargs"] = kwargs.get("env_kwargs")
                return {
                    "status": "completed",
                    "num_trajectories_coll": 2,
                    "num_trajectories_free": 3,
                    "planner_ran": True,
                }

            with mock.patch.object(generate_trajectories, "BASE", Path(tmpdir)), mock.patch.object(
                generate_trajectories.environments, "EnvConveyor2D", FakeEnv, create=True
            ), mock.patch.object(
                generate_trajectories, "generate_collision_free_trajectories", side_effect=fake_generate
            ):
                generate_trajectories.experiment.__wrapped__(
                    env_id="EnvConveyor2D",
                    robot_id="RobotPlanarDisk",
                    scale=1.2,
                    num_trajectories=5,
                    seed=7,
                    debug=False,
                    device="cpu",
                    results_dir=str(launcher_results_dir),
                )

            self.assertEqual(
                observed["results_dir"],
                Path(tmpdir)
                / "data_trajectories"
                / "EnvConveyor2D-RobotPlanarDisk-multiscale-hybrid"
                / "scale_1.20"
                / "7",
            )
            self.assertEqual(
                observed["metadata"],
                {
                    "env_id": "EnvConveyor2D",
                    "robot_id": "RobotPlanarDisk",
                    "num_trajectories": 5,
                    "scale": 1.2,
                    "seed": 7,
                    "status": "started",
                },
            )
            self.assertEqual(observed["env_kwargs"], {"scale": 1.2})
            self.assertEqual(
                observed["args"],
                {
                    "threshold_start_goal_pos": 0.5,
                    "obstacle_cutoff_margin": 0.05,
                    "env_scale": 1.2,
                    "seed": 7,
                },
            )

            final_metadata = yaml.safe_load((observed["results_dir"] / "metadata.yaml").read_text())
            self.assertEqual(final_metadata["status"], "completed")
            self.assertEqual(final_metadata["num_trajectories_generated"], 5)
            self.assertEqual(final_metadata["num_trajectories_generated_coll"], 2)
            self.assertEqual(final_metadata["num_trajectories_generated_free"], 3)

    def test_experiment_passes_scale_when_env_supports_it_outside_multiscale_mode(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            save_dir = Path(tmpdir) / "plain_results"
            save_dir.mkdir(parents=True)
            observed = {}

            class FakeEnv:
                def __init__(self, tensor_args=None, scale=1.0, **kwargs):
                    pass

            def fake_generate(env_id, robot_id, num_trajectories, results_dir, **kwargs):
                observed["results_dir"] = Path(results_dir)
                observed["env_kwargs"] = kwargs.get("env_kwargs")
                return {
                    "status": "completed",
                    "num_trajectories_coll": 0,
                    "num_trajectories_free": 1,
                    "planner_ran": True,
                }

            with mock.patch.object(generate_trajectories.environments, "EnvConveyor2D", FakeEnv, create=True), mock.patch.object(
                generate_trajectories, "generate_collision_free_trajectories", side_effect=fake_generate
            ):
                generate_trajectories.experiment.__wrapped__(
                    env_id="EnvConveyor2D",
                    robot_id="RobotPlanarDisk",
                    scale=1.4,
                    num_trajectories=1,
                    seed=5,
                    debug=False,
                    device="cpu",
                    results_dir=str(save_dir),
                )

            self.assertEqual(observed["results_dir"], save_dir)
            self.assertEqual(observed["env_kwargs"], {"scale": 1.4})
            self.assertFalse((save_dir / "args.yaml").exists())

    def test_experiment_skips_scale_when_env_constructor_does_not_support_it(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            launcher_results_dir = Path(tmpdir) / "generate_multiscale_data_hybrid" / "seed_dir"
            launcher_results_dir.mkdir(parents=True)
            observed = {}

            class FakeEnvNoScale:
                def __init__(self, tensor_args=None, **kwargs):
                    pass

            def fake_generate(env_id, robot_id, num_trajectories, results_dir, **kwargs):
                observed["env_kwargs"] = kwargs.get("env_kwargs")
                observed["results_dir"] = Path(results_dir)
                return {
                    "status": "completed",
                    "num_trajectories_coll": 0,
                    "num_trajectories_free": 1,
                    "planner_ran": True,
                }

            with mock.patch.object(generate_trajectories, "BASE", Path(tmpdir)), mock.patch.object(
                generate_trajectories.environments, "EnvNoScale", FakeEnvNoScale, create=True
            ), mock.patch.object(
                generate_trajectories, "generate_collision_free_trajectories", side_effect=fake_generate
            ):
                generate_trajectories.experiment.__wrapped__(
                    env_id="EnvNoScale",
                    robot_id="RobotPlanarDisk",
                    scale=1.1,
                    num_trajectories=1,
                    seed=9,
                    debug=False,
                    device="cpu",
                    results_dir=str(launcher_results_dir),
                )

            self.assertIsNone(observed["env_kwargs"])
            args_data = yaml.safe_load((observed["results_dir"] / "args.yaml").read_text())
            self.assertEqual(args_data["env_scale"], 1.1)

    def test_experiment_converts_planner_exception_into_metadata_and_empty_tensors(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            launcher_results_dir = Path(tmpdir) / "generate_multiscale_data_hybrid" / "seed_dir"
            launcher_results_dir.mkdir(parents=True)

            with mock.patch.object(generate_trajectories, "BASE", Path(tmpdir)), mock.patch.object(
                generate_trajectories,
                "generate_collision_free_trajectories",
                side_effect=RuntimeError("planner blew up"),
            ):
                generate_trajectories.experiment.__wrapped__(
                    env_id="EnvConveyor2D",
                    robot_id="RobotPlanarDisk",
                    scale=1.3,
                    num_trajectories=4,
                    seed=11,
                    debug=False,
                    device="cpu",
                    results_dir=str(launcher_results_dir),
                )

            save_dir = (
                Path(tmpdir)
                / "data_trajectories"
                / "EnvConveyor2D-RobotPlanarDisk-multiscale-hybrid"
                / "scale_1.30"
                / "11"
            )
            metadata = yaml.safe_load((save_dir / "metadata.yaml").read_text())
            self.assertEqual(metadata["status"], "planner_exception")
            self.assertEqual(metadata["num_trajectories_generated"], 0)
            self.assertEqual(tuple(torch.load(save_dir / "trajs-free.pt").shape), (0,))
            self.assertEqual(tuple(torch.load(save_dir / "trajs-collision.pt").shape), (0,))


class GenerateCollisionFreeTrajectoriesTests(unittest.TestCase):
    def test_returns_nonfatal_status_when_no_valid_start_goal_found(self):
        class FakeEnv:
            def __init__(self, tensor_args=None, **kwargs):
                pass

            def is_start_goal_valid_for_data_gen(self, robot, start_state_pos, goal_state_pos):
                return False

        class FakeRobot:
            q_dim = 2

            def __init__(self, tensor_args=None):
                pass

        class FakeTask:
            def __init__(self, env, robot, obstacle_cutoff_margin, tensor_args):
                pass

            def random_coll_free_q(self, n_samples):
                return torch.zeros((n_samples, 2))

        with tempfile.TemporaryDirectory() as tmpdir:
            with mock.patch.object(generate_trajectories.environments, "FakeEnv", FakeEnv, create=True), mock.patch.object(
                generate_trajectories.robots, "FakeRobot", FakeRobot, create=True
            ), mock.patch.object(generate_trajectories, "PlanningTask", FakeTask):
                result = generate_trajectories.generate_collision_free_trajectories(
                    "FakeEnv",
                    "FakeRobot",
                    3,
                    tmpdir,
                    n_tries=2,
                    tensor_args={"device": "cpu", "dtype": torch.float32},
                )

            self.assertEqual(result["status"], "no_valid_start_goal")
            self.assertEqual(tuple(torch.load(Path(tmpdir) / "trajs-free.pt").shape), (0,))
            self.assertEqual(tuple(torch.load(Path(tmpdir) / "trajs-collision.pt").shape), (0,))
            self.assertFalse((Path(tmpdir) / "results_data_dict.pickle").exists())

    def test_zero_free_trajectories_skip_visualization_and_keep_results(self):
        class FakeEnv:
            def __init__(self, tensor_args=None, **kwargs):
                pass

            def is_start_goal_valid_for_data_gen(self, robot, start_state_pos, goal_state_pos):
                return True

            def get_skill_pos_seq_l(self, robot, start_pos, goal_pos):
                return []

            def get_rrt_connect_params(self, robot):
                return {}

            def get_gpmp2_params(self, robot):
                return {}

        class FakeRobot:
            q_dim = 2

            def __init__(self, tensor_args=None):
                pass

            def get_position(self, trajs):
                raise AssertionError("visualization should be skipped when no free trajectories exist")

        class FakeTask:
            def __init__(self, env, robot, obstacle_cutoff_margin, tensor_args):
                pass

            def random_coll_free_q(self, n_samples):
                return torch.tensor([[0.0, 0.0], [1.0, 0.0]])

            def get_collision_fields(self):
                return None

            def compute_fraction_free_trajs(self, trajs):
                return 0.0

            def compute_collision_intensity_trajs(self, trajs):
                return 1.0

            def compute_success_free_trajs(self, trajs):
                return False

            def get_trajs_collision_and_free(self, trajs):
                coll = torch.ones((2, 4, 4))
                return coll, None

        class FakeMultiSampleBasedPlanner:
            def __init__(self, *args, **kwargs):
                pass

        class FakeHybridPlanner:
            def __init__(self, *args, **kwargs):
                pass

            def optimize(self, debug=False, print_times=True, return_iterations=True):
                return [torch.ones((2, 4, 4))]

        class ShouldNotRenderVisualizer:
            def __init__(self, task):
                raise AssertionError("visualizer should not be created when no free trajectories exist")

        with tempfile.TemporaryDirectory() as tmpdir:
            with mock.patch.object(generate_trajectories.environments, "FakeEnv", FakeEnv, create=True), mock.patch.object(
                generate_trajectories.robots, "FakeRobot", FakeRobot, create=True
            ), mock.patch.object(generate_trajectories, "PlanningTask", FakeTask), mock.patch.object(
                generate_trajectories, "RRTConnect", lambda **kwargs: object()
            ), mock.patch.object(generate_trajectories, "MultiSampleBasedPlanner", FakeMultiSampleBasedPlanner), mock.patch.object(
                generate_trajectories, "GPMP2", lambda **kwargs: object()
            ), mock.patch.object(generate_trajectories, "HybridPlanner", FakeHybridPlanner), mock.patch.object(
                generate_trajectories, "PlanningVisualizer", ShouldNotRenderVisualizer
            ):
                result = generate_trajectories.generate_collision_free_trajectories(
                    "FakeEnv",
                    "FakeRobot",
                    2,
                    tmpdir,
                    tensor_args={"device": "cpu", "dtype": torch.float32},
                )

            self.assertEqual(result["status"], "zero_free_trajectories")
            self.assertEqual(result["num_trajectories_coll"], 2)
            self.assertEqual(result["num_trajectories_free"], 0)
            self.assertEqual(tuple(torch.load(Path(tmpdir) / "trajs-free.pt").shape), (0,))
            with open(Path(tmpdir) / "results_data_dict.pickle", "rb") as handle:
                results_data = pickle.load(handle)
            self.assertIn("trajs_iters_coll", results_data)


if __name__ == "__main__":
    unittest.main()
