import torch


def build_query_grid(limits, target_size, tensor_args):
    """
    Build an exact 2D query grid over workspace limits.

    Returns:
        X: [H, W]
        Y: [H, W]
        query: [H*W, 1, 2]
    """
    if target_size <= 1:
        raise ValueError(f'target_size must be > 1, got {target_size}')

    xs = torch.linspace(limits[0][0], limits[1][0], steps=target_size, **tensor_args)
    ys = torch.linspace(limits[0][1], limits[1][1], steps=target_size, **tensor_args)
    X, Y = torch.meshgrid(xs, ys, indexing='xy')
    query = torch.stack((X.flatten(), Y.flatten()), dim=-1).view(-1, 1, 2)
    return X, Y, query


def sample_sdf_on_grid(env, target_size):
    """
    Analytically sample environment SDF on an exact 2D grid.

    Expects env to be instantiated with precompute_sdf_obj_fixed=False.

    Returns:
        sdf: [H, W]
    """
    if env.dim != 2:
        raise NotImplementedError('sample_sdf_on_grid currently supports only 2D environments.')

    tensor_args = env.tensor_args
    if tensor_args is None:
        tensor_args = {'device': env.limits.device, 'dtype': env.limits.dtype}

    X, _, query = build_query_grid(env.limits, target_size=target_size, tensor_args=tensor_args)
    sdf = env.compute_sdf(query, reshape_shape=X.shape)
    return sdf


def build_raw_sdf_channels(sdf_cur, sdf_ref):
    """
    Build raw 2-channel representation:
        channels[0] = sdf_cur
        channels[1] = sdf_cur - sdf_ref

    Returns:
        channels: [2, H, W]
    """
    if sdf_cur.shape != sdf_ref.shape:
        raise ValueError(
            f'sdf_cur and sdf_ref must have identical shape, got {tuple(sdf_cur.shape)} and {tuple(sdf_ref.shape)}'
        )
    if sdf_cur.dim() != 2:
        raise ValueError(f'Expected 2D SDF tensors [H, W], got {tuple(sdf_cur.shape)}')

    delta_sdf = sdf_cur - sdf_ref
    channels = torch.stack((sdf_cur, delta_sdf), dim=0)
    return channels
