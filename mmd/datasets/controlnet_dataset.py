import os
import re
from glob import glob

import numpy as np
import torch

from mmd.datasets.normalization import DatasetNormalizer
from mmd.models.helpers.map_encoder import resize_sdf

from .trajectories import TrajectoryDataset, dataset_base_dir


class ControlNetTrajectoryDataset(TrajectoryDataset):

    def __init__(
        self,
        sdf_cache_dir=None,
        sdf_target_size=64,
        sdf_channels_cache_dir=None,
        sdf_channels_target_size=256,
        normalizer_dataset_subdir=None,
        **kwargs,
    ):
        self.sdf_cache_dir = sdf_cache_dir
        self.sdf_target_size = sdf_target_size
        self.sdf_channels_cache_dir = sdf_channels_cache_dir
        self.sdf_channels_target_size = sdf_channels_target_size
        self.normalizer_dataset_subdir = normalizer_dataset_subdir
        self.traj_scales = []
        self.sdf_cache = {}
        self.sdf_metadata = {}
        self.use_sdf_channels_cache = False
        base_dir = os.path.join(dataset_base_dir, kwargs['dataset_subdir'])
        metadata_subdir = self._find_metadata_subdir(base_dir)
        super().__init__(metadata_subdir=metadata_subdir, **kwargs)

        if self.normalizer_dataset_subdir is not None:
            normalizer_root = self._resolve_dataset_root(self.normalizer_dataset_subdir)
            normalizer_fields = self._load_reference_normalizer_fields(
                dataset_root=normalizer_root,
                robot=self.robot,
                include_velocity=self.include_velocity,
                tensor_args=self.tensor_args,
            )
            normalizer_name = kwargs.get('normalizer', 'LimitsNormalizer')
            self.normalizer = DatasetNormalizer(normalizer_fields, normalizer=normalizer_name)
            self.normalize_all_data(*self.normalizer_keys)

        traj_normalizer = self.normalizer.normalizers[self.field_key_traj]
        pos_dim = self.robot.q_dim
        self.traj_pos_mins = traj_normalizer.mins[:pos_dim].detach().float().cpu()
        self.traj_pos_maxs = traj_normalizer.maxs[:pos_dim].detach().float().cpu()

        if self.sdf_channels_cache_dir is not None:
            self.use_sdf_channels_cache = True
            self.sdf_channels_cache_dir = self._resolve_sdf_channels_cache_dir(self.sdf_channels_cache_dir)
            self.sdf_cache = self._load_sdf_channels_cache()
        else:
            self.sdf_cache_dir = self._resolve_sdf_cache_dir(self.sdf_cache_dir)
            self.sdf_cache = self._load_sdf_cache()

    @staticmethod
    def _find_metadata_subdir(base_dir):
        default = os.path.join(base_dir, '0')
        if os.path.isfile(os.path.join(default, 'metadata.yaml')):
            return '0'
        checked = [default]
        for entry in sorted(os.listdir(base_dir)):
            entry_path = os.path.join(base_dir, entry)
            if not entry.startswith('scale_') or not os.path.isdir(entry_path):
                continue
            for seed_dir in sorted(os.listdir(entry_path)):
                candidate = os.path.join(entry_path, seed_dir)
                if not os.path.isdir(candidate):
                    continue
                checked.append(candidate)
                if os.path.isfile(os.path.join(candidate, 'metadata.yaml')):
                    return os.path.join(entry, seed_dir)
        raise FileNotFoundError(
            f'Could not find metadata.yaml in any of: {checked}'
        )

    @staticmethod
    def _resolve_dataset_root(dataset_subdir):
        if os.path.isabs(dataset_subdir):
            return dataset_subdir
        return os.path.join(dataset_base_dir, dataset_subdir)

    @staticmethod
    def _load_reference_normalizer_fields(dataset_root, robot, include_velocity, tensor_args):
        if not os.path.isdir(dataset_root):
            raise FileNotFoundError(f'Normalizer dataset root does not exist: {dataset_root}')

        trajs_free_l = []
        for current_dir, _, files in os.walk(dataset_root, topdown=True):
            if 'trajs-free.pt' not in files:
                continue
            trajs_free_l.append(
                torch.load(
                    os.path.join(current_dir, 'trajs-free.pt'),
                    map_location=tensor_args['device'],
                ).to(**tensor_args)
            )

        if len(trajs_free_l) == 0:
            raise RuntimeError(f'No trajs-free.pt files found under normalizer dataset root: {dataset_root}')

        trajs_free = torch.cat(trajs_free_l)
        trajs_free_pos = robot.get_position(trajs_free)
        trajs = trajs_free if include_velocity else trajs_free_pos
        task = torch.cat((trajs_free_pos[..., 0, :], trajs_free_pos[..., -1, :]), dim=-1)
        return {'traj': trajs, 'task': task}

    def _resolve_sdf_cache_dir(self, sdf_cache_dir):
        repo_root = os.path.dirname(dataset_base_dir)
        if sdf_cache_dir is None:
            model_id = f"{self.metadata['env_id']}-{self.metadata['robot_id']}"
            return os.path.join(repo_root, 'data_trained_models', model_id, 'controlnet', 'sdf_cache')
        if os.path.isabs(sdf_cache_dir):
            return sdf_cache_dir
        return os.path.join(repo_root, sdf_cache_dir)

    def _resolve_sdf_channels_cache_dir(self, sdf_channels_cache_dir):
        repo_root = os.path.dirname(dataset_base_dir)
        if os.path.isabs(sdf_channels_cache_dir):
            return sdf_channels_cache_dir
        return os.path.join(repo_root, sdf_channels_cache_dir)

    @staticmethod
    def _parse_scale(scale_dir_name):
        match = re.fullmatch(r'scale_(\d+(?:\.\d+)?)', scale_dir_name)
        if match is None:
            raise ValueError(f'Invalid scale directory name: {scale_dir_name}')
        return round(float(match.group(1)), 2)

    def load_trajectories(self):
        trajs_free_l = []
        task_id = 0
        n_trajs = 0

        scale_dirs = []
        for entry in sorted(os.listdir(self.base_dir)):
            entry_path = os.path.join(self.base_dir, entry)
            if not os.path.isdir(entry_path):
                continue
            if not entry.startswith('scale_'):
                continue
            scale = self._parse_scale(entry)
            scale_dirs.append((scale, entry_path))
        scale_dirs.sort(key=lambda item: item[0])

        if len(scale_dirs) == 0:
            scale = round(float(self.args.get('env_scale', 1.0)), 2)
            scale_dirs.append((scale, self.base_dir))

        for scale, scale_dir in scale_dirs:
            traj_files = sorted(glob(os.path.join(scale_dir, '**', 'trajs-free.pt'), recursive=True))
            for traj_file in traj_files:
                trajs_free_tmp = torch.load(
                    traj_file,
                    map_location=self.tensor_args['device'],
                )
                trajectories_idx = n_trajs + np.arange(len(trajs_free_tmp))
                self.map_task_id_to_trajectories_id[task_id] = trajectories_idx
                for traj_idx in trajectories_idx:
                    self.map_trajectory_id_to_task_id[traj_idx] = task_id

                self.traj_scales.extend([scale] * len(trajs_free_tmp))
                task_id += 1
                n_trajs += len(trajs_free_tmp)
                trajs_free_l.append(trajs_free_tmp)

        if len(trajs_free_l) == 0:
            raise RuntimeError(
                f'No trajs-free.pt files found under {self.base_dir}.'
            )

        trajs_free = torch.cat(trajs_free_l)
        trajs_free_pos = self.robot.get_position(trajs_free)

        if self.include_velocity:
            trajs = trajs_free
        else:
            trajs = trajs_free_pos
        self.fields[self.field_key_traj] = trajs

        task = torch.cat((trajs_free_pos[..., 0, :], trajs_free_pos[..., -1, :]), dim=-1)
        self.fields[self.field_key_task] = task

    def _load_sdf_cache(self):
        if not os.path.isdir(self.sdf_cache_dir):
            raise FileNotFoundError(f'SDF cache directory not found: {self.sdf_cache_dir}')

        sdf_cache = {}
        scales_in_data = sorted(set(self.traj_scales))
        for scale in scales_in_data:
            sdf_path = os.path.join(self.sdf_cache_dir, f'sdf_scale_{scale:.2f}.pt')
            if not os.path.isfile(sdf_path):
                raise FileNotFoundError(
                    f'Missing SDF for scale {scale:.2f}: {sdf_path}. '
                    f'Run precompute_sdfs.py for required scales.'
                )

            sdf_obj = torch.load(sdf_path, map_location='cpu')
            if isinstance(sdf_obj, dict):
                if 'sdf' not in sdf_obj:
                    raise ValueError(f"Cached SDF dict at {sdf_path} has no 'sdf' key. Keys: {sorted(sdf_obj.keys())}")
                sdf_tensor = sdf_obj['sdf']
                sdf_limits = sdf_obj.get('env_limits', sdf_obj.get('limits', self.env.limits.detach().cpu()))
            else:
                sdf_tensor = sdf_obj
                sdf_limits = self.env.limits.detach().cpu()
            sdf_grid = resize_sdf(sdf_tensor, target_size=self.sdf_target_size).squeeze(0).contiguous()
            sdf_cache[scale] = sdf_grid.float()
            self.sdf_metadata[scale] = {
                'sdf_limits': self._validate_limits(sdf_limits, sdf_path),
                'target_size': torch.tensor(int(self.sdf_target_size), dtype=torch.long),
            }

        return sdf_cache

    def _load_sdf_channels_cache(self):
        if not os.path.isdir(self.sdf_channels_cache_dir):
            raise FileNotFoundError(f'SDF channels cache directory not found: {self.sdf_channels_cache_dir}')

        sdf_cache = {}
        scales_in_data = sorted(set(self.traj_scales))
        for scale in scales_in_data:
            sdf_path = os.path.join(self.sdf_channels_cache_dir, f'sdf_channels_scale_{scale:.2f}.pt')
            if not os.path.isfile(sdf_path):
                raise FileNotFoundError(
                    f'Missing SDF channels for scale {scale:.2f}: {sdf_path}. '
                    f'Run precompute_sdf_channels.py for required scales.'
                )

            sdf_obj = torch.load(sdf_path, map_location='cpu')
            if not isinstance(sdf_obj, dict) or 'channels' not in sdf_obj:
                raise ValueError(
                    f'Expected dict with key "channels" in {sdf_path}, got type={type(sdf_obj)}'
                )
            self._validate_channels_metadata(sdf_obj, sdf_path)

            channels = sdf_obj['channels']
            if channels.dim() != 3:
                raise ValueError(
                    f'Expected channels with shape [C, H, W] in {sdf_path}, got {tuple(channels.shape)}'
                )
            if channels.shape[0] != 2:
                raise ValueError(
                    f'Expected 2 channels [sdf_cur, delta_sdf] in {sdf_path}, got {channels.shape[0]}'
                )
            if channels.shape[-1] != self.sdf_channels_target_size or channels.shape[-2] != self.sdf_channels_target_size:
                raise ValueError(
                    f'Expected channels spatial size {self.sdf_channels_target_size}x{self.sdf_channels_target_size} '
                    f'in {sdf_path}, got {tuple(channels.shape[-2:])}'
                )

            sdf_cache[scale] = channels.contiguous().float()
            self.sdf_metadata[scale] = {
                'sdf_limits': self._validate_limits(sdf_obj['limits'], sdf_path),
                'target_size': torch.tensor(int(sdf_obj['target_size']), dtype=torch.long),
            }

        return sdf_cache

    @staticmethod
    def _validate_limits(limits, sdf_path):
        if not torch.is_tensor(limits):
            limits = torch.tensor(limits, dtype=torch.float32)
        limits = limits.detach().float().cpu()
        if limits.shape != (2, 2):
            raise ValueError(f'Expected SDF limits with shape [2, 2] in {sdf_path}, got {tuple(limits.shape)}')
        return limits

    def _validate_channels_metadata(self, sdf_obj, sdf_path):
        required_keys = {'channels', 'limits', 'scale', 'target_size', 'channel_order', 'version'}
        missing_keys = sorted(required_keys - set(sdf_obj.keys()))
        if missing_keys:
            raise ValueError(f'Missing SDF channel metadata keys in {sdf_path}: {missing_keys}')
        if int(sdf_obj['version']) != 1:
            raise ValueError(f"Expected SDF channel cache version 1 in {sdf_path}, got {sdf_obj['version']}")
        if list(sdf_obj['channel_order']) != ['sdf_cur', 'delta_sdf']:
            raise ValueError(
                f"Expected channel_order ['sdf_cur', 'delta_sdf'] in {sdf_path}, got {sdf_obj['channel_order']}"
            )
        if int(sdf_obj['target_size']) != self.sdf_channels_target_size:
            raise ValueError(
                f"Expected target_size={self.sdf_channels_target_size} in {sdf_path}, got {sdf_obj['target_size']}"
            )
        self._validate_limits(sdf_obj['limits'], sdf_path)

    def __getitem__(self, index):
        data = super().__getitem__(index)
        scale = self.traj_scales[index]
        data['sdf_grid'] = self.sdf_cache[scale].clone()
        data['sdf_limits'] = self.sdf_metadata[scale]['sdf_limits'].clone()
        data['traj_pos_mins'] = self.traj_pos_mins.clone()
        data['traj_pos_maxs'] = self.traj_pos_maxs.clone()
        return data
