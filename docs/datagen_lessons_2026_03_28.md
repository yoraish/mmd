# Data Generation Lessons — 2026-03-28

Lessons captured from the hybrid dataset generation session. Apply these before
touching `generate_multiscale_data_hybrid.py` or `MultiProcessor`/`MultiSampleBasedPlanner`.

---

## L1 — `IdentityPlanner` must always use `optimize_sequentially=True`

**Rule**: Never set `optimize_sequentially=False` for a `MultiSampleBasedPlanner`
wrapping `IdentityPlanner`.

**Why**: `IdentityPlanner.optimize()` returns the same CUDA tensor it was given (the
skill waypoint sequence). With `optimize_sequentially=False`, forkserver workers receive
this tensor via pickling, then attempt to return it through the pool result queue.
PyTorch raises:
```
RuntimeError: Attempted to send CUDA tensor received from another process;
this is not currently supported. Consider cloning before sending.
```
Workers do not own the shared-memory handle of a tensor received from the parent — they
cannot re-send it. `IdentityPlanner` has nothing to parallelise (it returns fixed
waypoints N times), so `optimize_sequentially=True` is also semantically correct.

**How to apply**: In `_run_hybrid_planner()`, always:
```python
planner_skill = MultiSampleBasedPlanner(
    skill_planner, n_trajectories=n_trajectories,
    max_processes=-1, optimize_sequentially=True,  # must stay True
)
```

---

## L2 — `MultiProcessor.__init__` calls `set_start_method` every time

**Rule**: Wrap `mp.set_start_method(start_method)` in a `try/except RuntimeError` inside
`MultiProcessor.__init__` in `deps/motion_planning_baselines/mp_baselines/planners/multi_processing.py`.

**Why**: Python/PyTorch only allows `set_start_method` to be called once per process.
The skill path creates 3 `MultiSampleBasedPlanner` objects → 3 `MultiProcessor` objects
→ 3 calls to `set_start_method`. The 2nd call raises `RuntimeError: context has already
been set`, which is caught by the outer `try/except`, silently marking every context as
failed. `num_collected` stays 0 for all 1500 attempts.

**How to apply** (already done, keep this fix in place):
```python
def __init__(self, max_processes=-1, start_method='forkserver', **kwargs):
    try:
        mp.set_start_method(start_method)
    except RuntimeError:
        pass  # already set to same method — safe to ignore
    self.pool = mp.Pool(...)
```

---

## L3 — Paper's `optimize_sequentially=True` is designed for SLURM, not single-machine

**Rule**: On a single machine, always use `optimize_sequentially=False` for RRT* planners
or accept ~40 minutes per context.

**Why**: The original `generate_trajectories.py` uses `optimize_sequentially=True`
because the paper ran 500 separate SLURM jobs (one per start-goal context), each with
its own process. On a single machine with one process per scale, `True` serialises all
20 RRT* calls: `20 × rrt_max_time` per stage × 2 stages = 40 minutes per context.
With `optimize_sequentially=False`, the 20 workers run in a `mp.Pool` in parallel:
wall time per stage ≈ `rrt_max_time` → ~2.5 minutes per context.

**How to apply**: Use `optimize_sequentially=False` for `RRTConnect`/`RRTStar`
planners, `True` for `IdentityPlanner` (see L1).

---

## L4 — Skip rate grows with env scale at `rrt_max_time=60s`

**Rule**: For scales ≥ 1.3, consider `--rrt_max_time 120` or higher to keep skip rate
below 50%.

**Why**: At larger scales, the conveyor belts occupy more of the workspace, narrowing
valid corridors. With only 60s, RRT* fails to find a path for the majority of the 20
workers, leaving too few partial paths for GPMP2 to refine. Measured skip rates:

| Scale | Skip rate (rrt_max_time=60s) |
|-------|------------------------------|
| 1.0 | 33% |
| 1.1 | 37% |
| 1.2 | 45% |
| 1.3 | 51% |
| 1.4 | 51% |
| 1.5 | 63% |

At 60s, scale 1.5 needed 110 total contexts to collect 500 trajectories. At 120s,
expect 40–50 total contexts for the same yield — roughly 2× per-context time but
3–4× fewer wasted attempts.

**How to apply**: For future runs targeting high-scale data quality:
```bash
--rrt_max_time 120   # scales 1.3–1.5
--rrt_max_time 60    # scales 1.0–1.2 (sufficient)
```

---

## L5 — CudaIPC warning at process end is harmless

**Rule**: Ignore `[W CudaIPCTypes.cpp:15] Producer process has been terminated before
all shared CUDA tensors released`.

**Why**: This warning fires when forkserver worker processes are reaped by the pool
before explicitly releasing their CUDA shared-memory handles. All trajectory data is
already saved to disk before teardown. No data loss occurs.

**To suppress (cosmetic only)**: Add `.clone()` in `MultiProcessor._wrapper` before
returning results, so workers return owned copies rather than borrowed handles.
