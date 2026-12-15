"""Check the GPU path before any long run (design log, 2026-12-14 and 2026-12-15).

Part 1 (always), two checks; the script exits non-zero if either fails:
  (a) Port: a small planted sequence run on the CPU and on the GPU with the same
      settings (float32, native k-means, lean memory). Same algorithm and random
      draws, so per-snapshot NMI must agree within 0.02 (only rounding differs).
  (b) k-means: the native k-means on the GPU must reach scikit-learn's inertia
      (within 1%) on PMI matrices.
  The CPU default (float64, scikit-learn k-means) is printed for information only:
  the native k-means draws different random numbers, which alone moves single
  snapshots of a small graph by up to ~0.2 NMI (as a different seed does).

Part 2 (with --data): both study bases, PRINTED and OURS (OURS uses PMI window 2, an
extra dense n x n product), on the first --snapshots (at least 3) snapshots of a
generated 30K-node Birth-Death sequence. Three snapshots give a first, an interior and a
last snapshot: only an interior one holds t-1, t and t+1 together, which is the full
memory pattern of the Eq. 14 lookahead. It reports time per snapshot and phase, an
estimate of a full run from the observed first, interior and last costs, how often
Eq. 6's loop hit its cap, and GPU memory. The memory figures are estimates (the CuPy
pool size and the device's used memory after the run), not a measured peak of every
allocation, so leave a margin when choosing the GPU and the SLURM limits.

    python scripts/cluster/gpu_smoke.py
    python scripts/cluster/gpu_smoke.py --data data/birthdeath_paper/seed1
"""

import argparse
import sys
import time
from pathlib import Path

from dgc.data.loaders import load_birthdeath
from dgc.data.synthetic import ScheduledEvent, SyntheticConfig, generate
from dgc.methods import dygmf as D
from dgc.methods.lookahead import LookaheadAdapter
from dgc.runner.run import run_lookahead_sequence
from dgc.tracking.tracker import Tracker

SMALL = SyntheticConfig(6, 40, 5, 0.3, 0.02, 0.02, [ScheduledEvent(2, "merge")])
SMALL_PARAMS = {"r": 12, "n_iter": 60, "k_max": 10}
GPU_LIKE = {"dtype": "float32", "kmeans_impl": "native", "lean_memory": True}
MODES = {
    "cpu-default": {},  # information only
    "cpu-gpulike": GPU_LIKE,
    "gpu": GPU_LIKE | {"backend": "cupy"},
}


def run(snapshots, ann, params, seed=1):
    adapter = LookaheadAdapter(D.DyGMFCore(D.DyGMFConfig(**params), seed=seed))
    start = time.perf_counter()
    out = run_lookahead_sequence(adapter, Tracker(0.3), snapshots, ann)
    return out, time.perf_counter() - start


def part1() -> bool:
    import cupy  # pyright: ignore[reportMissingImports]

    dev = cupy.cuda.Device()
    print(
        f"GPU: {cupy.cuda.runtime.getDeviceProperties(dev.id)['name'].decode()}, "
        f"{dev.mem_info[1] / 2**30:.0f} GiB"
    )
    snapshots, ann = generate(SMALL, seed=3)
    nmi = {}
    for mode, extra in MODES.items():
        out, secs = run(snapshots, ann, SMALL_PARAMS | extra)
        nmi[mode] = [r["nmi"] for r in out.rows]
        print(f"{mode:12s} {secs:6.1f}s  NMI per snapshot: {[round(x, 3) for x in nmi[mode]]}")
    gap = max(abs(a - b) for a, b in zip(nmi["cpu-gpulike"], nmi["gpu"], strict=True))
    port_ok = gap <= 0.02
    print(f"(a) port: max |NMI gpu - cpu-gpulike| = {gap:.4f}:", "PASS" if port_ok else "FAIL")

    import numpy as np

    from dgc.methods import backend as bk

    ratios = []
    for seed in range(4):
        snaps, _ = generate(SMALL, seed=seed)
        _, adj = D.adjacency(snaps[2])
        m = D.ppmi(adj, 2)
        _, sk = bk.fit_kmeans(m, 6, 10, seed, "sklearn")
        _, nat = bk.fit_kmeans(cupy.asarray(m, dtype=cupy.float32), 6, 10, seed, "native", True)
        ratios.append(nat / sk)
    kmeans_ok = float(np.mean(ratios)) <= 1.01
    print(
        f"(b) k-means: GPU native / sklearn inertia = {[round(r, 4) for r in ratios]}:",
        "PASS" if kmeans_ok else "FAIL",
    )
    ok = port_ok and kmeans_ok
    print("Part 1:", "PASS" if ok else "FAIL")
    return ok


def full_run_estimate(rows: list[dict], wall: float, n_full: int) -> float:
    """Seconds for an n_full-snapshot run from the observed per-snapshot method time:
    first + (n_full - 2) x mean interior + last, plus the per-snapshot overhead outside
    the method (loading, tracking, scoring) seen in this run."""
    cost = [sum(v for k, v in row.items() if k.startswith("time_")) for row in rows]
    interior = sum(cost[1:-1]) / len(cost[1:-1])
    overhead = max(0.0, wall - sum(cost)) / len(cost)
    return cost[0] + (n_full - 2) * interior + cost[-1] + n_full * overhead


def part2(data: Path, n_snapshots: int) -> None:
    import cupy  # pyright: ignore[reportMissingImports]

    sys.path.insert(0, str(Path(__file__).parent))
    from repro_deviations import OURS, PRINTED

    snapshots, ann = load_birthdeath(data, 100000, seed=1, include_unassigned=True)
    print(
        f"Loaded {len(snapshots)} snapshots, {len(snapshots[0].nodes)} nodes, "
        f"{len(snapshots[0].edges)} edges at t0; piloting the first {n_snapshots}"
    )
    pool = cupy.get_default_memory_pool()
    for name, base in (("PRINTED", PRINTED), ("OURS", OURS)):
        pool.free_all_blocks()
        params = {k: v for k, v in base.items() if k != "k_mode"}
        out, secs = run(snapshots[:n_snapshots], ann, params)
        cupy.cuda.Device().synchronize()
        free, total = cupy.cuda.runtime.memGetInfo()
        print(
            f"\n{name}: {n_snapshots} snapshots in {secs / 60:.1f} min. GPU memory "
            f"(estimates, not a measured peak): CuPy pool {pool.total_bytes() / 2**30:.1f} "
            f"GiB, device in use {(total - free) / 2**30:.1f} of {total / 2**30:.0f} GiB"
        )
        for i, row in enumerate(out.rows):
            kind = "first" if i == 0 else "last" if i == len(out.rows) - 1 else "interior"
            timing = {k[5:]: round(v, 1) for k, v in row.items() if k.startswith("time_")}
            print(
                f"  t={row['t']} ({kind:8s}) k={row.get('k')} NMI={row['nmi']:.3f} "
                f"centre loop capped={row.get('centre_loop_capped')} seconds={timing}"
            )
        est = full_run_estimate(out.rows, secs, len(snapshots))
        print(
            f"  Estimated full run ({len(snapshots)} snapshots): {est / 60:.0f} min "
            "(first + interior x (n - 2) + last, plus observed overhead)"
        )
    print("\nSet --time in repro_array.sbatch from the larger estimate, with a margin.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=None)
    parser.add_argument("--snapshots", type=int, default=3)
    args = parser.parse_args()
    if args.snapshots < 3:
        parser.error("--snapshots must be at least 3 (an interior snapshot is needed)")
    ok = part1()
    if args.data is not None:
        part2(args.data, args.snapshots)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
