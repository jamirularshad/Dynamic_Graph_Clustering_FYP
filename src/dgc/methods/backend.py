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


def sqdist(a: Any, b: Any) -> Any:
    """Pairwise squared Euclidean distances between the rows of a and b."""
    xp = xp_of(a, b)
    d = (a * a).sum(1)[:, None] + (b * b).sum(1)[None, :] - 2 * a @ b.T
    return xp.maximum(d, 0.0)


def kmeanspp(x: Any, k: int, seed: int) -> Any:
    """Standard k-means++ seeding (one candidate per step), host random draws."""
    xp = xp_of(x)
    rng = np.random.default_rng(seed)
    n = len(x)
    chosen = [int(rng.integers(n))]
    closest = sqdist(x, x[chosen[0] : chosen[0] + 1])[:, 0]
    for _ in range(1, k):
        weights = to_host(closest).astype(np.float64)
        total = weights.sum()
        idx = int(rng.choice(n, p=weights / total)) if total > 0 else int(rng.integers(n))
        chosen.append(idx)
        closest = xp.minimum(closest, sqdist(x, x[idx : idx + 1])[:, 0])
    return x[xp.asarray(chosen)].copy()


def kmeans_native(
    x: Any, k: int, n_init: int, seed: int, max_iter: int = 300, tol: float = 1e-4
) -> tuple[np.ndarray, float, Any]:
    """Lloyd k-means with k-means++ restarts; returns host labels, inertia and centres.

    The stopping rule follows scikit-learn: stop when the summed squared centre shift
    falls below tol times the mean per-feature variance of x. An empty cluster keeps
    its previous centre.
    """
    xp = xp_of(x)
    k = min(k, len(x))
    rng = np.random.default_rng(seed)
    threshold = tol * float(x.var(axis=0).mean())
    arange_k = xp.arange(k)
    best: tuple[np.ndarray, float, Any] | None = None
    for _ in range(n_init):
        centres = kmeanspp(x, k, int(rng.integers(2**31 - 1)))
        for _ in range(max_iter):
            labels = sqdist(x, centres).argmin(axis=1)
            onehot = (labels[:, None] == arange_k[None, :]).astype(x.dtype)
            counts = onehot.sum(axis=0)
            new = (onehot.T @ x) / xp.maximum(counts, 1)[:, None]
            new = xp.where((counts == 0)[:, None], centres, new)
            shift = float(((new - centres) ** 2).sum())
            centres = new
            if shift <= threshold:
                break
        dist = sqdist(x, centres)
        labels = dist.argmin(axis=1)
        inertia = float(dist.min(axis=1).sum())
        if best is None or inertia < best[1]:
            best = (to_host(labels), inertia, centres)
    assert best is not None
    return best


def fit_kmeans(x: Any, k: int, n_init: int, seed: int, impl: str) -> tuple[np.ndarray, float]:
    """k-means labels (host) and inertia, by scikit-learn or the native version."""
    if impl == "sklearn":
        from sklearn.cluster import KMeans

        km = KMeans(n_clusters=k, n_init=n_init, random_state=seed)  # pyright: ignore[reportArgumentType]
        km.fit(to_host(x))
        return np.asarray(km.labels_), float(km.inertia_)  # pyright: ignore[reportArgumentType]
    if impl == "native":
        labels, inertia, _ = kmeans_native(x, k, n_init, seed)
        return labels, inertia
    raise ValueError(f"unknown kmeans_impl {impl!r}; known: {list(KMEANS_IMPLS)}")
