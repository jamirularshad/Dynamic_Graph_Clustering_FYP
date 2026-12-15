"""Array backend for DyG-MF: NumPy on the CPU (default) or CuPy on a CUDA GPU.

The method code is written against an array module `xp` (NumPy or CuPy expose the same
API for everything used here). Index arrays and masks stay on the host and are moved
to the device with `dev` just before they index a device array. Random draws always
come from host NumPy generators, so a CPU and a GPU run of the same seed start from the
same numbers; they then differ only by floating-point rounding (and by float32 when
that dtype is chosen).

`kmeans_native` is a plain k-means++ / Lloyd k-means written against `xp`, for the GPU
path, where scikit-learn cannot run. It is not bit-identical to scikit-learn's KMeans
(which uses greedy k-means++ and Elkan/Lloyd variants), so results reported for the
default CPU configuration keep using scikit-learn.
"""

from types import ModuleType
from typing import Any

import numpy as np

BACKENDS = ("numpy", "cupy")
DTYPES = ("float64", "float32")
KMEANS_IMPLS = ("sklearn", "native")


def get_xp(name: str) -> ModuleType:
    """The array module for a backend name."""
    if name == "numpy":
        return np
    if name == "cupy":
        import cupy  # pyright: ignore[reportMissingImports]  # pip install -e ".[gpu]"

        return cupy
    raise ValueError(f"unknown backend {name!r}; known: {list(BACKENDS)}")


def xp_of(*arrays: Any) -> ModuleType:
    """The array module of the given arrays (NumPy when CuPy is not installed)."""
    try:
        import cupy  # pyright: ignore[reportMissingImports]
    except ImportError:
        return np
    return cupy.get_array_module(*arrays)


def to_host(a: Any) -> np.ndarray:
    """A NumPy copy of a device array; NumPy arrays pass through unchanged."""
    return a if isinstance(a, np.ndarray) else a.get()


def synchronize(xp: ModuleType) -> None:
    """Wait for queued GPU work, so wall-clock phase timings are meaningful."""
    if xp is not np:
        xp.cuda.Device().synchronize()


BLOCK = 2048  # rows per block in lean-memory mode


def row_sqnorms(a: Any, lean: bool = False) -> Any:
    """Squared Euclidean norm of each row. Lean mode works in row blocks, so no
    temporary of a's full size is made (each row's sum is unchanged)."""
    if not lean:
        return (a * a).sum(1)
    xp = xp_of(a)
    out = xp.empty(len(a), dtype=a.dtype)
    for start in range(0, len(a), BLOCK):
        block = a[start : start + BLOCK]
        out[start : start + BLOCK] = (block * block).sum(1)
    return out


def sqdist(a: Any, b: Any, lean: bool = False) -> Any:
    """Pairwise squared Euclidean distances between the rows of a and b.

    Lean mode (the GPU default) avoids temporaries the size of a or b: the result
    equals the default up to floating-point rounding."""
    xp = xp_of(a, b)
    if not lean:
        d = (a * a).sum(1)[:, None] + (b * b).sum(1)[None, :] - 2 * a @ b.T
        return xp.maximum(d, 0.0)
    d = a @ b.T
    d *= -2
    d += row_sqnorms(a, lean)[:, None]
    d += row_sqnorms(b, lean)[None, :]
    return xp.maximum(d, 0.0, out=d)


def mean_column_variance(x: Any, lean: bool = False) -> float:
    """Mean over columns of each column's variance (scikit-learn's tolerance scale)."""
    if not lean:
        return float(x.var(axis=0).mean())
    mu = x.mean(axis=0)
    acc = None
    for start in range(0, len(x), BLOCK):
        dev = x[start : start + BLOCK] - mu
        part = (dev * dev).sum(axis=0)
        acc = part if acc is None else acc + part
    assert acc is not None
    return float((acc / len(x)).mean())


def kmeanspp(x: Any, k: int, seed: int, lean: bool = False) -> Any:
    """Greedy k-means++ seeding, as in scikit-learn's `kmeans_plusplus`: at each step,
    2 + ln(k) candidates are drawn in proportion to their squared distance to the
    nearest chosen centre, and the one that most lowers the total distance is kept.
    Random draws are on the host, so CPU and GPU runs draw the same candidates."""
    xp = xp_of(x)
    rng = np.random.default_rng(seed)
    n = len(x)
    trials = 2 + int(np.log(k))
    chosen = [int(rng.integers(n))]
    closest = sqdist(x, x[chosen[0] : chosen[0] + 1], lean)[:, 0]
    potential = float(closest.sum())
    for _ in range(1, k):
        if potential <= 0:  # every point already coincides with a centre
            chosen.append(int(rng.integers(n)))
            continue
        cumulative = np.cumsum(to_host(closest).astype(np.float64))
        draws = rng.random(trials) * cumulative[-1]
        candidates = np.minimum(np.searchsorted(cumulative, draws), n - 1)
        # Squared distance of every point to each candidate: trials x n.
        to_cand = sqdist(x[xp.asarray(candidates)], x, lean)
        new_closest = xp.minimum(closest[None, :], to_cand)
        totals = to_host(new_closest.sum(axis=1))
        best = int(np.argmin(totals))
        chosen.append(int(candidates[best]))
        closest, potential = new_closest[best], float(totals[best])
    return x[xp.asarray(chosen)].copy()


def kmeans_native(
    x: Any,
    k: int,
    n_init: int,
    seed: int,
    max_iter: int = 300,
    tol: float = 1e-4,
    lean: bool = False,
) -> tuple[np.ndarray, float, Any]:
    """Lloyd k-means with k-means++ restarts; returns host labels, inertia and centres.

    The stopping rule follows scikit-learn: stop when the summed squared centre shift
    falls below tol times the mean per-feature variance of x. An empty cluster keeps
    its previous centre.
    """
    xp = xp_of(x)
    k = min(k, len(x))
    rng = np.random.default_rng(seed)
    threshold = tol * mean_column_variance(x, lean)
    arange_k = xp.arange(k)
    best: tuple[np.ndarray, float, Any] | None = None
    for _ in range(n_init):
        centres = kmeanspp(x, k, int(rng.integers(2**31 - 1)), lean)
        for _ in range(max_iter):
            labels = sqdist(x, centres, lean).argmin(axis=1)
            onehot = (labels[:, None] == arange_k[None, :]).astype(x.dtype)
            counts = onehot.sum(axis=0)
            new = (onehot.T @ x) / xp.maximum(counts, 1)[:, None]
            new = xp.where((counts == 0)[:, None], centres, new)
            shift = float(((new - centres) ** 2).sum())
            centres = new
            if shift <= threshold:
                break
        dist = sqdist(x, centres, lean)
        labels = dist.argmin(axis=1)
        inertia = float(dist.min(axis=1).sum())
        if best is None or inertia < best[1]:
            best = (to_host(labels), inertia, centres)
    assert best is not None
    return best


def fit_kmeans(
    x: Any, k: int, n_init: int, seed: int, impl: str, lean: bool = False
) -> tuple[np.ndarray, float]:
    """k-means labels (host) and inertia, by scikit-learn or the native version."""
    if impl == "sklearn":
        from sklearn.cluster import KMeans

        km = KMeans(n_clusters=k, n_init=n_init, random_state=seed)  # pyright: ignore[reportArgumentType]
        km.fit(to_host(x))
        return np.asarray(km.labels_), float(km.inertia_)  # pyright: ignore[reportArgumentType]
    if impl == "native":
        labels, inertia, _ = kmeans_native(x, k, n_init, seed, lean=lean)
        return labels, inertia
    raise ValueError(f"unknown kmeans_impl {impl!r}; known: {list(KMEANS_IMPLS)}")
