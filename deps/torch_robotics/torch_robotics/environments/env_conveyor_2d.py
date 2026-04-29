"""
MIT License

Copyright (c) 2024 Yorai Shaoul

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""
# General imports.
import numpy as np
import torch
from matplotlib import pyplot as plt
from typing import List
# Project imports.
from torch_robotics.environments.env_base import EnvBase
from torch_robotics.environments.primitives import ObjectField, MultiSphereField, MultiBoxField
from torch_robotics.environments.utils import create_grid_spheres
from torch_robotics.torch_utils.torch_utils import DEFAULT_TENSOR_ARGS
from torch_robotics.visualizers.planning_visualizer import create_fig_and_axes


class EnvConveyor2D(EnvBase):

    def __init__(self,
                 name='EnvConveyor2D',
                 tensor_args=None,
                 precompute_sdf_obj_fixed=True,
                 sdf_cell_size=0.005,
                 scale=1.0,
                 **kwargs
                 ):

        obj_list = [
            MultiSphereField(
                np.array([]),  # (n, 2) array of sphere centers.
                np.array([]),  # (n, ) array of sphere radii.
                tensor_args=tensor_args
            ),
            MultiBoxField(
                np.array([
                    [0, 0],
                    [0, 0.35],
                    [0, -0.35]
                ]),
                np.array([
                    [0.8 * scale, 0.1],
                    [1.0 * scale, 0.1],
                    [1.0 * scale, 0.1]
                ]),
                tensor_args=tensor_args
            ),

        ]
        self.scale = scale
        print(f"Creating EnvConveyor2D with sdf cell size {sdf_cell_size}.")
        super().__init__(
            name=name,
            limits=torch.tensor([[-1, -1], [1, 1]], **tensor_args),  # Environments limits.
            obj_fixed_list=[ObjectField(obj_list, 'conveyor2d')],
            precompute_sdf_obj_fixed=precompute_sdf_obj_fixed,
            sdf_cell_size=sdf_cell_size,
            tensor_args=tensor_args,
            scale=scale,
            **kwargs
        )

    def get_rrt_connect_params(self, robot=None):
        params = dict(
            n_iters=10000,
            step_size=0.01,
            n_radius=0.05,
            n_pre_samples=50000,
            max_time=50
        )

        from torch_robotics.robots import RobotPlanarDisk
        if isinstance(robot, RobotPlanarDisk):
            return params
        else:
            raise NotImplementedError

    def get_gpmp2_params(self, robot=None):
        params = dict(
            n_support_points=64,
            dt=0.04,
            opt_iters=2,
            num_samples=64,
            sigma_start=1e-5,
            sigma_gp=1e-2,
            sigma_goal_prior=1e-5,
            sigma_coll=1e-5,
            step_size=1e-1,
            sigma_start_init=1e-4,
            sigma_goal_init=1e-4,
            sigma_gp_init=0.2,
            sigma_start_sample=1e-4,
            sigma_goal_sample=1e-4,
            solver_params={
                'delta': 1e-2,
                'trust_region': True,
                'method': 'cholesky',
            },
        )

        from torch_robotics.robots import RobotPlanarDisk
        if isinstance(robot, RobotPlanarDisk):
            return params
        else:
            raise NotImplementedError

    def get_chomp_params(self, robot=None):
        params = dict(
            n_support_points=64,
            dt=0.04,
            opt_iters=1,  # Keep this 1 for visualization
            weight_prior_cost=1e-4,
            step_size=0.05,
            grad_clip=0.05,
            sigma_start_init=0.001,
            sigma_goal_init=0.001,
            sigma_gp_init=0.3,
            pos_only=False,
        )

        from torch_robotics.robots import RobotPlanarDisk
        if isinstance(robot, RobotPlanarDisk):
            return params
        else:
            raise NotImplementedError

    def get_skill_pos_seq_l(self, robot=None, start_pos=None, goal_pos=None) -> List[torch.Tensor]:
        from torch_robotics.robots import RobotPlanarDisk
        if isinstance(robot, RobotPlanarDisk):
            # Scale the corridor x-extent with the environment scale so that the
            # skill endpoints stay safely outside the scaled belts at all scales.
            # At scale=1.0 this equals the original 0.6; at scale=1.5 it becomes
            # 0.9, maintaining >=0.18 clearance from the widened bottom belt
            # (vs. the 0.10 clearance of the fixed 0.6 which enters the
            # collision zone for scale >= 1.2 given robot+margin = 0.105).
            skill_x = min(0.6 * self.scale, 0.9)

            skill0_start = torch.tensor([-skill_x, -0.2], **self.tensor_args)
            skill0_end = torch.tensor([skill_x, -0.2], **self.tensor_args)
            skill0 = torch.stack(
                [torch.lerp(skill0_start, skill0_end, alpha) for alpha in torch.linspace(0, 1, 30, **self.tensor_args)])
            skill1_start = torch.tensor([skill_x, 0.2], **self.tensor_args)
            skill1_end = torch.tensor([-skill_x, 0.2], **self.tensor_args)
            skill1 = torch.stack(
                [torch.lerp(skill1_start, skill1_end, alpha) for alpha in torch.linspace(0, 1, 30, **self.tensor_args)])
            skill_pos_sequence_l = [skill0, skill1]
            return skill_pos_sequence_l
        else:
            raise NotImplementedError

    def compute_traj_data_adherence(self, path: torch.Tensor):
        # Compute the data adherence of the path.
        # A trajectory is said to be "adhering" if it has either
        # 1. Entered the top corridor from the right and left from the left.
        # 2. Entered the bottom corridor from the left and left from the right.
        # Iterate through the path and find the time, if any, agent passes
        # through entrance, middle, and exit of a corridor.
        t_top_corridor = torch.tensor([-3, -2, -1], **self.tensor_args)  # t_enter, t_middle, t_exit
        t_bottom_corridor = torch.tensor([-3, -2, -1], **self.tensor_args)  # t_enter, t_middle, t_exit
        q_top_corridor = torch.tensor([[0.6, 0.2], [0.0, 0.2], [-0.6, 0.2]], **self.tensor_args)
        q_bottom_corridor = torch.tensor([[-0.6, -0.2], [0.0, -0.2], [0.6, -0.2]], **self.tensor_args)
        for t in range(path.shape[0]):
            # Always only check the next available waypoint.
            next_available_ix_top = torch.argmin(t_top_corridor)
            q_top_next = q_top_corridor[next_available_ix_top, :]
            if torch.norm(path[t, :] - q_top_next) < 0.2:
                t_top_corridor[next_available_ix_top] = t
            next_available_ix_bottom = torch.argmin(t_bottom_corridor)
            q_bottom_next = q_bottom_corridor[next_available_ix_bottom, :]
            if torch.norm(path[t, :] - q_bottom_next) < 0.2:
                t_bottom_corridor[next_available_ix_bottom] = t
        if torch.all(t_top_corridor != -1) or torch.all(t_bottom_corridor != -1):
            return 1
        else:
            return 0

def sample_maps(scale, target_size=256):
    env = EnvConveyor2D(
        scale=scale,
        precompute_sdf_obj_fixed=False,
        tensor_args=DEFAULT_TENSOR_ARGS,
    )
    xs = torch.linspace(env.limits[0][0], env.limits[1][0], steps=target_size, **DEFAULT_TENSOR_ARGS)
    ys = torch.linspace(env.limits[0][1], env.limits[1][1], steps=target_size, **DEFAULT_TENSOR_ARGS)
    X, Y = torch.meshgrid(xs, ys, indexing='xy')
    query = torch.stack((X.flatten(), Y.flatten()), dim=-1).view(-1, 1, 2)
    sdf_full = env.compute_sdf(query, reshape_shape=X.shape)
    box_field = env.obj_fixed_list[0].fields[1]
    sdf_box_only = box_field.compute_signed_distance(query).reshape(X.shape)
    diff = sdf_full - sdf_box_only
    print(f"scale={scale}")
    print(f"  full range     = [{sdf_full.min().item():.6f}, {sdf_full.max().item():.6f}]")
    print(f"  box-only range = [{sdf_box_only.min().item():.6f}, {sdf_box_only.max().item():.6f}]")
    print(f"  diff range     = [{diff.min().item():.6f}, {diff.max().item():.6f}]")
    print(f"  max |diff|     = {diff.abs().max().item():.6f}")
    print(f"  mean |diff|    = {diff.abs().mean().item():.6f}")
    print(f"  changed pixels = {(diff.abs() > 1e-6).sum().item()} / {diff.numel()}")
    return sdf_full, sdf_box_only

if __name__ == '__main__':

    from pathlib import Path
    
    # Get mmd root directory and create media subdirectory
    mmd_root = Path(__file__).resolve().parents[4]  # Navigate to /home/.../mmd/
    output_dir = mmd_root / 'media'
    output_dir.mkdir(exist_ok=True)
    scale = 1.5
    env = EnvConveyor2D(
        precompute_sdf_obj_fixed=True,
        sdf_cell_size=0.005,
        tensor_args=DEFAULT_TENSOR_ARGS,
        scale=scale
    )
    print(f"Scaled extra objects by factor {scale}.")
    # Save environment rendering
    fig, ax = create_fig_and_axes(env.dim)
    env.render(ax)
    output_path = output_dir / 'env_conveyor_2d.png'
    plt.savefig(str(output_path), dpi=150, bbox_inches='tight')
    print(f"Saved: {output_path}")
    plt.close()

    sdf_full_10, sdf_box_10 = sample_maps(scale=1.0)
    sdf_full_15, sdf_box_15 = sample_maps(scale=1.5)
    delta_full = sdf_full_15 - sdf_full_10
    delta_box = sdf_box_15 - sdf_box_10
    delta_diff = delta_full - delta_box
    print("delta comparison")
    print(f"  max |delta diff|  = {delta_diff.abs().max().item():.6f}")
    print(f"  mean |delta diff| = {delta_diff.abs().mean().item():.6f}")
    print(f"  changed pixels    = {(delta_diff.abs() > 1e-6).sum().item()} / {delta_diff.numel()}")

    # Save SDF only
    # fig, ax = create_fig_and_axes(env.dim)
    # env.render_sdf(ax, fig)
    # output_path = output_dir / 'env_conveyor_2d_sdf.png'
    # plt.savefig(str(output_path), dpi=150, bbox_inches='tight')
    # print(f"Saved: {output_path}")
    # plt.close()

    # truncate_distance = 0.1
    # Save normalized truncated SDF
    # fig, ax = create_fig_and_axes(env.dim)
    # env.render_normalized_truncated_sdf(
    #     ax=ax,
    #     fig=fig,
    #     truncate_distance=truncate_distance,
    #     cmap='coolwarm',
    #     draw_zero_level=True,
    # )
    # output_path = output_dir / f'env_conveyor_2d_normalized_truncated_sdf_t{truncate_distance:.2f}.png'
    # plt.savefig(str(output_path), dpi=150, bbox_inches='tight')
    # print(f"Saved: {output_path}")
    # plt.close()
    # # Optional: inspect the tensor directly
    # normalized_truncated_sdf = env.grid_map_sdf_obj_fixed.get_normalized_truncated_sdf_tensor(
    #     truncate_distance=truncate_distance
    # )
    # print(
    #     f"Normalized truncated SDF shape: {normalized_truncated_sdf.shape}, "
    #     f"range: [{normalized_truncated_sdf.min().item():.3f}, {normalized_truncated_sdf.max().item():.3f}]"
    # )

    # Save SDF and gradient
    # fig, ax = create_fig_and_axes(env.dim)
    # env.render_sdf(ax, fig)
    # env.render_grad_sdf(ax, fig)
    # output_path = output_dir / 'env_conveyor_2d_sdf_gradient.png'
    # plt.savefig(str(output_path), dpi=150, bbox_inches='tight')
    # print(f"Saved: {output_path}")
    # plt.close()
    # print(f"Environment limits: {env.limits}")
    # print(f"SDF tensor shape: {env.grid_map_sdf_obj_fixed.sdf_tensor.shape}")
    # print(f"cmap_dim: {env.grid_map_sdf_obj_fixed.cmap_dim}")
    # print(f"cell_size: {env.grid_map_sdf_obj_fixed.cell_size}")
    # print(f"map_dim: {env.grid_map_sdf_obj_fixed.map_dim}")
    # env = EnvConveyor2D(
    #     precompute_sdf_obj_fixed=True,
    #     sdf_cell_size=0.01,
    #     tensor_args=DEFAULT_TENSOR_ARGS
    # )
    # fig, ax = create_fig_and_axes(env.dim)
    # env.render(ax)
    # plt.show()

    # # Render sdf
    # fig, ax = create_fig_and_axes(env.dim)
    # env.render_sdf(ax, fig)

    # # Render gradient of sdf
    # env.render_grad_sdf(ax, fig)
    # plt.show()
