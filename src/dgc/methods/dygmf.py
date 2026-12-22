"""DyG-MF reimplementation (Li et al., WWW 2025), following docs/design_log.md D1-D9.

Per snapshot: positive NetMF PMI matrix M (window T); temporal landmark selection (Eq. 6 with the
corrected centre update); landmark factorisation M00 ~ Phi Psi (Eqs. 8/15); then the
separated factorisation (Eq. 10, first-line form) over non-landmark nodes with
C = P Phi, H = Psi Q and the bi-clustering regulariser (Eq. 13). Labels come from
k-means with k_t on the rows of C (design log D2, revised: argmax fragments clusters
whenever r > k). After the first snapshot only dynamic nodes (Eq. 14) are
re-estimated; static nodes keep their embedding row.

Dense matrices throughout. `backend: numpy` (default) suits graphs of up to a few
thousand nodes; `backend: cupy` runs the same code on a CUDA GPU for the paper-scale
(30K-node) reproduction (see `methods/backend.py`).

Paper-printed switches (design log, 2026-12-14). Each defaults to our earlier
behaviour, so existing configs reproduce exactly; the other value is the paper's printed
choice or our reading of it: `pmi_window` (1 = printed formula, positive part),
`centre_update` ("printed" = Eq. 7), `absent_lambda` ("global" = one lambda for every
node after the first snapshot), `readout` ("argmax" = Eq. 2),
`p_init` ("random"), `eq10_form` ("m00" = Eq. 10's second line), `bcr_scope`
("nonlandmarks" = subsets of all non-landmarks, section 4.1), plus `r`, `s`, `k_max` in
the config. `promoted_landmarks` ("keep") fixes a bug: a static node newly selected as
a landmark was re-initialised, so its embedding changed although it was static.
`centre_distances` ("fresh") fixes another: when Eq. 6's loop hit its iteration cap,
landmarks were chosen from distances one centre update old.
The optimiser is ours, a heuristic alternating scheme with frozen-degree penalties
(multiplicative updates, joint over subsets, fixed iteration count, degrees frozen
between F refreshes): the paper gives no update rules, and no descent guarantee is
claimed.
"""

import dataclasses
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy import sparse
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import kmeans_plusplus

from dgc.data.types import GraphSnapshot
from dgc.methods import backend as bk
from dgc.methods import scores as sc
from dgc.methods.backend import sqdist, to_host, xp_of
from dgc.methods.base import StepResult
from dgc.methods.budget import BUDGET_RULES, BudgetRule

EPS = 1e-10
SCORERS = ("eq14", "one_step", "ewma", "profile", "combined", "random")
# Each random phase of each snapshot draws from its own stream, keyed by (seed, t, phase),
# so a policy that changes how many nodes are updated cannot shift the random choices of
# any other phase or later snapshot (paired comparisons across budgets stay aligned).
RNG_PHASES = ("elbow", "centres", "score", "landmark_init", "separated", "readout")
# Recorded in every manifest. Runs before Week 4b drew all phases from one shared
# generator, so their method outputs reproduce only at their own commits.
RNG_SCHEME = "per-phase-v1"
CENTRE_UPDATES = ("corrected", "printed")
ABSENT_LAMBDAS = ("zero", "global")
CENTRE_DISTANCES = ("stale", "fresh")
READOUTS = ("kmeans", "argmax")
P_INITS = ("pmi", "random")
EQ10_FORMS = ("factors", "m00")
BCR_SCOPES = ("dynamic", "nonlandmarks")
PROMOTED_LANDMARKS = ("reinit", "keep")


@dataclass(frozen=True)
class DyGMFConfig:
    """Hyperparameters; defaults are the paper's section 5 settings where reported.

    `r` is a fixed embedding width and should bound every k_t (default k_max); the
    paper's r = 1000 is not used because the read-out needs r close to k.
    `scorer` picks the dynamic-node score: "eq14" is the paper's (it uses t+1 when the
    lookahead adapter supplies it); the others are causal estimators from `scores`.
    `budget` picks how many nodes the score selects (`methods/budget.py`): "fixed" is
    the paper's ceil(mu * n); the adaptive rules use the caps and their own settings.
    """

    r: int = 20
    pmi_window: int = 2
    landmark_fraction: float = 0.5
    mu: float = 0.16
    lam: float = 0.2
    beta: float = 20.0
    s: int = 1
    n_iter: int = 100
    f_every: int = 5
    k_min: int = 2
    k_max: int = 20
    kmeans_iter: int = 100
    scorer: str = "eq14"
    ewma_gamma: float = 0.5
    budget: str = "fixed"
    min_fraction: float = 0.02
    max_fraction: float = 0.6
    mad_k: float = 2.0
    budget_quantile: float = 0.84
    budget_window: int = 3
    budget_tau: float = 0.0
    budget_schedule: dict[int, int] | None = None
    # Paper-faithful switches; defaults are our documented choices (see module docstring).
    centre_update: str = "corrected"
    absent_lambda: str = "zero"
    centre_distances: str = "stale"
    readout: str = "kmeans"
    p_init: str = "pmi"
    eq10_form: str = "factors"
    bcr_scope: str = "dynamic"
    promoted_landmarks: str = "reinit"
    # Compute backend. Defaults reproduce every earlier result bit for bit.
    backend: str = "numpy"
    dtype: str = "float64"
    kmeans_impl: str = "sklearn"
    # Lean memory: row-block arithmetic and no full-size temporaries, so 30K-node
    # snapshots fit a 32 GB GPU. None = on for the cupy backend, off otherwise. Off
    # reproduces every earlier result bit for bit; on agrees up to rounding.
    lean_memory: bool | None = None
    # Round 4 diagnostics. The PMI variant changes only the centre-relative term.
    eq14_mode: str = "original"
    landmark_init: str = "random"
    # Host sparse adjacency for the profile scorer. None selects it on CuPy and
    # retains the existing dense NumPy path. True enables CPU parity tests.
    profile_sparse: bool | None = None

    def __post_init__(self) -> None:
        if self.scorer not in SCORERS:
            raise ValueError(f"unknown scorer {self.scorer!r}; known: {list(SCORERS)}")
        if self.budget not in BUDGET_RULES:
            raise ValueError(f"unknown budget rule {self.budget!r}; known: {list(BUDGET_RULES)}")
        choices = {
            "eq14_mode": ("original", "topology", "shift", "pmi"),
            "landmark_init": ("random", "warm"),
            "centre_update": CENTRE_UPDATES,
            "absent_lambda": ABSENT_LAMBDAS,
            "centre_distances": CENTRE_DISTANCES,
            "readout": READOUTS,
            "p_init": P_INITS,
            "eq10_form": EQ10_FORMS,
            "bcr_scope": BCR_SCOPES,
            "promoted_landmarks": PROMOTED_LANDMARKS,
            "backend": bk.BACKENDS,
            "dtype": bk.DTYPES,
            "kmeans_impl": bk.KMEANS_IMPLS,
        }
        for name, allowed in choices.items():
            if getattr(self, name) not in allowed:
                raise ValueError(f"unknown {name} {getattr(self, name)!r}; known: {list(allowed)}")
        if self.eq14_mode != "original" and self.scorer != "eq14":
            raise ValueError("eq14_mode requires the eq14 scorer")
        if self.backend == "cupy" and self.scorer not in ("eq14", "random", "profile"):
            raise ValueError("backend cupy supports only the eq14, random and profile scorers")
        if self.backend == "cupy" and self.scorer == "profile" and self.profile_sparse is False:
            raise ValueError("backend cupy requires sparse profile scoring")


@dataclass
class _Frame:
    """One snapshot in matrix form, indexed by its sorted node list.

    `nodes`, `landmarks` and the edge endpoints `u`, `v` (positions in `nodes`) are
    host arrays; `pmi` and `centres` live on the backend's device. The dense adjacency
    is not stored (at 30K nodes each dense matrix is 3.4 GB): `adj` and
    `aligned_adj` build it when needed, with the same 0/1 values as before.
    """

    t: int
    nodes: np.ndarray
    u: np.ndarray
    v: np.ndarray
    pmi: Any
    backend: str = "numpy"  # a name, not the module, so states can be pickled
    dtype: Any = np.float64
    k: int = 0
    landmarks: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=int))
    centres: Any = field(default_factory=lambda: np.empty((0, 0)))
    centre_capped: bool = False  # Eq. 6's loop stopped at kmeans_iter without converging

    @property
    def adj(self) -> Any:
        return dense_adjacency(self.u, self.v, len(self.nodes), bk.get_xp(self.backend), self.dtype)

    def aligned_adj(self, target: np.ndarray) -> Any:
        """The adjacency re-indexed onto `target` nodes (absent nodes get zero rows and
        columns): equal to `reindex(self.adj, self.nodes, target)`."""
        u, v = self._aligned_edges(target)
        xp = bk.get_xp(self.backend)
        return dense_adjacency(u, v, len(target), xp, self.dtype)

    def _aligned_edges(self, target: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Host edge positions on the sorted target node index."""
        pos = np.searchsorted(target, self.nodes)
        inside = pos < len(target)
        present = np.zeros(len(self.nodes), dtype=bool)
        present[inside] = target[pos[inside]] == self.nodes[inside]
        where = np.where(present, pos, -1)
        uu, vv = where[self.u], where[self.v]
        keep = (uu >= 0) & (vv >= 0)
        return uu[keep], vv[keep]

    def sparse_aligned_adj(self, target: np.ndarray) -> sparse.csr_matrix:
        """The same 0/1 adjacency in CSR format, entirely on the host."""
        u, v = self._aligned_edges(target)
        rows, cols = np.concatenate((u, v)), np.concatenate((v, u))
        adj = sparse.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(target),) * 2)
        adj.data.fill(1.0)  # keep the dense path's binary semantics for duplicate edges
        return adj


def sparse_profile_scores(prev: _Frame, cur: _Frame, labels: dict[int, int], k: int) -> np.ndarray:
    """Community profiles on aligned host CSR matrices using the supplied past partition."""
    known = np.array([labels.get(int(x), sc.UNKNOWN) for x in cur.nodes], dtype=int)
    return sc.community_profile(
        cur.sparse_aligned_adj(cur.nodes), prev.sparse_aligned_adj(cur.nodes), known, k
    )


# ---- pure helpers ---------------------------------------------------------------


def edge_positions(snapshot: GraphSnapshot, nodes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Endpoints of every edge as positions in the sorted `nodes` array (host)."""
    if not snapshot.edges:
        return np.empty(0, dtype=int), np.empty(0, dtype=int)
    pairs = np.array(list(snapshot.edges), dtype=int)
    return np.searchsorted(nodes, pairs[:, 0]), np.searchsorted(nodes, pairs[:, 1])


def dense_adjacency(u: np.ndarray, v: np.ndarray, n: int, xp=np, dtype=np.float64) -> Any:
    """Dense symmetric 0/1 matrix (on `xp`) with ones at (u, v) and (v, u)."""
    adj = xp.zeros((n, n), dtype=dtype)
    if len(u):
        u_d, v_d = xp.asarray(u), xp.asarray(v)
        adj[u_d, v_d] = 1.0
        adj[v_d, u_d] = 1.0
    return adj


def adjacency(snapshot: GraphSnapshot, xp=np, dtype=np.float64) -> tuple[np.ndarray, Any]:
    """Sorted node array (host) and dense 0/1 adjacency matrix (on `xp`) of a snapshot."""
    nodes = np.array(sorted(snapshot.nodes), dtype=int)
    u, v = edge_positions(snapshot, nodes)
    return nodes, dense_adjacency(u, v, len(nodes), xp, dtype)


def ppmi(adj: np.ndarray, window: int = 2) -> np.ndarray:
    """Positive NetMF PMI (Qiu et al. 2018, one negative sample):
    max(log(vol / T * sum_{r=1..T} (D^-1 A)^r D^-1), 0). T = 1 is the paper's
    printed formula restricted to edges; design log D1 (revised) uses T = 2."""
    xp = xp_of(adj)
    deg = adj.sum(axis=1)
    vol = deg.sum()
    if vol == 0:
        return xp.zeros_like(adj)
    inv_deg = xp.where(deg > 0, 1 / xp.maximum(deg, EPS), 0.0)
    walk = inv_deg[:, None] * adj
    # The first power is walk itself (identity @ walk is exact), so it is not multiplied.
    # Everything below works in place on `total`: the values equal the earlier
    # out-of-place form, with two fewer n x n temporaries.
    total = walk if window == 1 else walk.copy()
    power = walk
    for _ in range(window - 1):
        power = power @ walk
        total += power
    del power, walk
    total *= vol / window
    total *= inv_deg[None, :]
    # log of entries above 1, zero elsewhere (log(1) = 0 exactly).
    xp.maximum(total, 1, out=total)
    xp.log(total, out=total)
    return total


def reindex(matrix: np.ndarray, old: np.ndarray, new: np.ndarray, rows: bool = True) -> np.ndarray:
    """Map a matrix indexed by `old` nodes onto `new` nodes; missing entries become 0.

    Columns are always re-indexed; rows too when `rows` is True.
    """
    xp = xp_of(matrix)
    pos = {int(n): i for i, n in enumerate(old)}
    keep_new = [i for i, n in enumerate(new) if int(n) in pos]
    keep_old = [pos[int(new[i])] for i in keep_new]
    kn, ko = xp.asarray(keep_new, dtype=int), xp.asarray(keep_old, dtype=int)
    if rows:
        out = xp.zeros((len(new), len(new)), dtype=matrix.dtype)
        # Row blocks: an exact copy without a gathered temporary of the full size.
        for start in range(0, len(kn), bk.BLOCK):
            sl = slice(start, start + bk.BLOCK)
            out[xp.ix_(kn[sl], kn)] = matrix[xp.ix_(ko[sl], ko)]
    else:
        out = xp.zeros((matrix.shape[0], len(new)), dtype=matrix.dtype)
        out[:, kn] = matrix[:, ko]
    return out


def elbow_k(
    rows, k_min: int, k_max: int, seed: int, impl: str = "sklearn", lean: bool = False
) -> int:
    """Elbow of the k-means inertia curve: max distance below the normalised chord."""
    k_max = min(k_max, len(rows) - 1)
    if k_max <= k_min:
        return max(1, min(k_min, len(rows)))
    ks = np.arange(k_min, k_max + 1)
    inertia = np.array([bk.fit_kmeans(rows, int(k), 3, seed, impl, lean)[1] for k in ks])
    span = inertia[0] - inertia[-1]
    if span <= 0:
        return int(k_min)
    x = (ks - ks[0]) / (ks[-1] - ks[0])
    y = (inertia - inertia[-1]) / span
    return int(ks[np.argmax(1 - x - y)])


def temporal_centres(
    m_t,
    m_prev,
    lam_per_node,
    k: int,
    seed: int,
    max_iter: int,
    update: str = "corrected",
    impl: str = "sklearn",
    final_distances: str = "stale",
    info: dict | None = None,
    lean: bool = False,
):
    """Eq. 6 by alternating assignment and a closed-form centre update.

    `update="corrected"` uses the true minimiser of Eq. 6 (design log P2):
    theta = sum(m_t + lam m_prev) / sum(1 + lam). `update="printed"` uses Eq. 7 exactly as
    printed: theta = sum((1 + lam)(m_t + m_prev)) / |Theta|, which at t = 1 (m_prev = 0,
    lam = 0) reduces to the plain mean, as the paper's first case states. The caller
    chooses lam per node (see `DyGMFCore._frame`).
    Returns the centres (k x n) and each node's combined distance to every centre.
    If the loop stops at `max_iter` without converging, the last distances predate the
    last centre update: `final_distances="stale"` returns them anyway (earlier
    behaviour, kept so frozen results reproduce), "fresh" recomputes them. If `info` is
    given, `info["capped"]` records whether the cap was reached.
    """
    xp = xp_of(m_t)
    if impl == "sklearn":
        centres, _ = kmeans_plusplus(to_host(m_t), n_clusters=k, random_state=seed)
        centres = xp.asarray(centres, dtype=m_t.dtype)
    else:
        centres = bk.kmeanspp(m_t, k, seed, lean)
    assign = None
    dist = xp.empty((len(m_t), k), dtype=m_t.dtype)
    converged = False
    for _ in range(max_iter):
        dist = sqdist(m_t, centres, lean) + lam_per_node[:, None] * sqdist(m_prev, centres, lean)
        new_assign = dist.argmin(axis=1)
        if assign is not None and bool((assign == new_assign).all()):
            converged = True
            break
        assign = new_assign
        for c in range(k):
            members = assign == c
            if bool(members.any()):
                lam_m = lam_per_node[members]
                if update == "corrected":
                    num = m_t[members] + lam_m[:, None] * m_prev[members]
                    centres[c] = num.sum(axis=0) / (1 + lam_m).sum()
                else:
                    num = (1 + lam_m)[:, None] * (m_t[members] + m_prev[members])
                    centres[c] = num.sum(axis=0) / int(members.sum())
    if info is not None:
        info["capped"] = not converged
    if not converged and final_distances == "fresh":
        dist = sqdist(m_t, centres, lean) + lam_per_node[:, None] * sqdist(m_prev, centres, lean)
    return centres, dist


def nearest_landmarks(dist: np.ndarray, n_landmarks: int) -> np.ndarray:
    """Each centre in turn takes its nearest unassigned nodes until its quota is met."""
    dist = to_host(dist)
    k = dist.shape[1]
    quotas = [n_landmarks // k + (1 if c < n_landmarks % k else 0) for c in range(k)]
    taken = np.zeros(len(dist), dtype=bool)
    chosen: list[int] = []
    for c in range(k):
        order = np.argsort(dist[:, c], kind="stable")
        picked = [int(i) for i in order if not taken[i]][: quotas[c]]
        taken[picked] = True
        chosen.extend(picked)
    return np.array(sorted(chosen), dtype=int)


def biclustering_penalty(c_block: np.ndarray, k: int) -> np.ndarray:
    """X with X_al = ||u_a/sqrt(d_a) - v_l/sqrt(d_l)||^2 from the bottom-k eigenvectors
    of the normalised Laplacian of the bipartite graph [[0, C], [C^T, 0]]."""
    xp = xp_of(c_block)
    n, r = c_block.shape
    s = xp.zeros((n + r, n + r), dtype=c_block.dtype)
    s[:n, n:] = c_block
    s[n:, :n] = c_block.T
    deg = s.sum(axis=1)
    inv_sqrt = xp.where(deg > 0, 1 / xp.sqrt(xp.maximum(deg, EPS)), 0.0)
    lap = xp.eye(n + r, dtype=c_block.dtype) - inv_sqrt[:, None] * s * inv_sqrt[None, :]
    _, vecs = xp.linalg.eigh(lap)
    f = vecs[:, : min(k, n + r)] * inv_sqrt[:, None]
    return sqdist(f[:n], f[n:])


def eq14_scores(
    w_rows: list[np.ndarray],
    centres: list[np.ndarray],
    current: int,
    lean: bool = False,
    term: str = "both",
) -> np.ndarray:
    """Eq. 14: topology change plus shift relative to the nearest centres.

    `w_rows` and `centres` hold the available snapshots among t-1, t, t+1, all
    re-indexed to the nodes at t; `current` is the position of t in those lists.
    Every term is per node (row), so lean mode computes it in row blocks and never
    builds the n x n matrices of mean rows and nearest centres.
    """
    if lean:
        xp = xp_of(w_rows[current])
        n = len(w_rows[current])
        out = xp.empty(n, dtype=w_rows[current].dtype)
        for start in range(0, n, bk.BLOCK):
            sl = slice(start, start + bk.BLOCK)
            out[sl] = eq14_scores([w[sl] for w in w_rows], centres, current, term=term)
        return out
    w_t = w_rows[current]
    w_bar = sum(w_rows) / len(w_rows)
    if term == "topology":
        return ((w_t - w_bar) ** 2).sum(axis=1)

    def nearest(cent: np.ndarray) -> np.ndarray:
        return cent[sqdist(w_t, cent).argmin(axis=1)]

    theta_t = nearest(centres[current])
    theta_bar = sum(nearest(c) for c in centres) / len(centres)
    shift = (((w_t - theta_t) - (w_bar - theta_bar)) ** 2).sum(axis=1)
    if term == "shift":
        return shift
    return ((w_t - w_bar) ** 2).sum(axis=1) + shift


def frame_scores(
    prev: _Frame, frame: _Frame, ahead: _Frame | None, mode: str, lean: bool
) -> np.ndarray:
    """Score aligned frames independently of factorisation for paired selection diagnostics."""
    nodes = frame.nodes
    w_rows = [prev.aligned_adj(nodes), frame.adj]
    centres = [reindex(prev.centres, prev.nodes, nodes, rows=False), frame.centres]
    if ahead is not None:
        w_rows.append(ahead.aligned_adj(nodes))
        centres.append(reindex(ahead.centres, ahead.nodes, nodes, rows=False))
    if mode != "pmi":
        term = "both" if mode == "original" else mode
        return eq14_scores(w_rows, centres, current=1, lean=lean, term=term)

    # Release the dense adjacency matrices before aligning PMI. Keep the
    # original nearest-centre convention (query every centre set at t).
    topo = eq14_scores(w_rows, centres, current=1, lean=lean, term="topology")
    del w_rows
    pmi_rows = [reindex(prev.pmi, prev.nodes, nodes), frame.pmi]
    if ahead is not None:
        pmi_rows.append(reindex(ahead.pmi, ahead.nodes, nodes))
    return topo + eq14_scores(pmi_rows, centres, current=1, lean=lean, term="shift")


def _row_normalise(x):
    xp = xp_of(x)
    sums = x.sum(axis=1, keepdims=True)
    uniform = xp.full_like(x, 1.0 / x.shape[1])
    return xp.where(sums > EPS, x / xp.maximum(sums, EPS), uniform)


def score_profile(scores: np.ndarray) -> dict[str, float]:
    """Shape of a score vector: share of exact zeros, and the median and 90th
    percentile of the positive scores (NaN when there are none)."""
    if not len(scores):
        return {}
    positive = scores[scores > 0]
    has = len(positive) > 0
    return {
        "score_zero_frac": float((scores == 0).mean()),
        "score_pos_median": float(np.median(positive)) if has else float("nan"),
        "score_pos_q90": float(np.quantile(positive, 0.9)) if has else float("nan"),
    }


def coordinate_agreement(old: np.ndarray, new: np.ndarray) -> dict[str, float]:
    """Do re-estimated landmark rows stay in the coordinates of the previous step?

    `old` and `new` hold the same landmark nodes' factor rows before and after
    re-estimation. `coord_cosine` is their mean row cosine as stored; `coord_cosine_matched`
    is the same after the best one-to-one matching of factor columns. A large gap means
    the latent axes were permuted, so frozen rows (kept in the old axes) and re-estimated
    rows (in the new axes) are no longer comparable.
    """
    if len(old) < 2:
        return {}
    old, new = to_host(old), to_host(new)

    def unit(x: np.ndarray, axis: int) -> np.ndarray:
        return x / (np.linalg.norm(x, axis=axis, keepdims=True) + EPS)

    def row_cosine(a: np.ndarray, b: np.ndarray) -> float:
        return float((unit(a, 1) * unit(b, 1)).sum(axis=1).mean())

    # Mean row cosine is linear in a column permutation, so matching on this gain
    # finds the permutation that maximises it (identity is one candidate).
    gain = unit(old, 1).T @ unit(new, 1)
    rows, cols = linear_sum_assignment(-gain)
    matched = np.empty_like(new)
    matched[:, rows] = new[:, cols]
    return {
        "coord_cosine": row_cosine(old, new),
        "coord_cosine_matched": row_cosine(old, matched),
    }


# ---- method ------------------------------------------------------------------------


class DyGMFCore:
    """DyG-MF state machine. `process(cur, nxt)` returns the output for `cur`.

    `nxt` is snapshot t+1 (the published lookahead) or None at the final snapshot.
    `k_schedule`, if given, is an oracle number of clusters per t (diagnostic only).
    """

    def __init__(self, config: DyGMFConfig, seed: int, k_schedule: dict[int, int] | None = None):
        self.cfg = config
        self.seed = seed
        self.k_schedule = k_schedule
        self.xp = bk.get_xp(config.backend)
        self.dtype = getattr(self.xp, config.dtype)
        self.lean = config.backend == "cupy" if config.lean_memory is None else config.lean_memory
        self.r: int | None = None
        self.prev: _Frame | None = None
        self.ahead: _Frame | None = None
        self.emb: dict[int, np.ndarray] = {}
        self.phi: dict[int, np.ndarray] = {}
        self.psi: dict[int, np.ndarray] = {}
        self.labels: dict[int, int] = {}
        self.history: np.ndarray | None = None
        self.budget_rule = BudgetRule(
            config.budget,
            config.mu,
            config.min_fraction,
            config.max_fraction,
            config.mad_k,
            config.budget_quantile,
            config.budget_window,
            config.budget_tau,
            config.budget_schedule,
        )
        self.last_budget: dict[str, Any] = {}
        self.diagnostics: dict[str, float] = {}
        self.last_scores = np.empty(0)  # selectable nodes' scores at the last step

    def _rng(self, t: int, phase: str) -> np.random.Generator:
        """The random stream for one phase of snapshot t."""
        return np.random.default_rng([self.seed, t, RNG_PHASES.index(phase)])

    def _seed(self, t: int, phase: str) -> int:
        return int(self._rng(t, phase).integers(2**31 - 1))

    def _dev(self, x):
        """A host array (index, mask or random draw) as a device array; no-op on NumPy."""
        return x if self.xp is np else self.xp.asarray(x)

    def _arr(self, x):
        """Host random draws as a device array in the configured dtype."""
        return self.xp.asarray(x, dtype=self.dtype)

    def _tick(self) -> float:
        bk.synchronize(self.xp)
        return time.perf_counter()

    def _uses_history(self) -> bool:
        """The EWMA history feeds only the causal scorers that read it."""
        return self.cfg.scorer not in ("eq14", "random") and not self._uses_sparse_profile()

    def _uses_sparse_profile(self) -> bool:
        return self.cfg.scorer == "profile" and (
            self.cfg.profile_sparse is True or self.cfg.backend == "cupy"
        )

    def _frame(self, snapshot: GraphSnapshot, prev: _Frame | None) -> _Frame:
        """Matrices, k_t, centres and landmarks for a snapshot (cached for lookahead)."""
        if self.ahead is not None and self.ahead.t == snapshot.t:
            return self.ahead
        cfg = self.cfg
        nodes = np.array(sorted(snapshot.nodes), dtype=int)
        u, v = edge_positions(snapshot, nodes)
        pmi = ppmi(dense_adjacency(u, v, len(nodes), self.xp, self.dtype), cfg.pmi_window)
        frame = _Frame(snapshot.t, nodes, u, v, pmi, cfg.backend, self.dtype)
        n = len(nodes)
        if self.k_schedule is not None:
            frame.k = min(self.k_schedule[snapshot.t], n)
        else:
            frame.k = elbow_k(
                frame.pmi,
                cfg.k_min,
                cfg.k_max,
                self._seed(frame.t, "elbow"),
                cfg.kmeans_impl,
                self.lean,
            )
        if prev is None:
            m_prev = self.xp.zeros_like(frame.pmi)
            lam = np.zeros(n)
        else:
            m_prev = reindex(prev.pmi, prev.nodes, nodes)
            present = np.isin(nodes, prev.nodes)
            # Missing-history policy, separate from the centre formula: "zero" (ours)
            # gives nodes absent at t-1 lam = 0; "global" (the literal print) uses one lam
            # after the first snapshot, with an absent node's m_{t-1} row zero.
            global_lam = cfg.absent_lambda == "global"
            lam = np.full(n, cfg.lam) if global_lam else np.where(present, cfg.lam, 0.0)
        info: dict = {}
        frame.centres, dist = temporal_centres(
            frame.pmi,
            m_prev,
            self._arr(lam),
            frame.k,
            self._seed(frame.t, "centres"),
            cfg.kmeans_iter,
            cfg.centre_update,
            cfg.kmeans_impl,
            cfg.centre_distances,
            info,
            self.lean,
        )
        frame.centre_capped = bool(info["capped"])
        del m_prev
        n_landmarks = max(frame.k, round(self.cfg.landmark_fraction * n))
        frame.landmarks = nearest_landmarks(dist, min(n_landmarks, n))
        return frame

    def process(self, cur: GraphSnapshot, nxt: GraphSnapshot | None) -> StepResult:
        timings: dict[str, float] = {}
        start = self._tick()
        frame = self._frame(cur, self.prev)
        if self.prev is not None and self.cfg.eq14_mode != "pmi":
            # The previous PMI only served as m_{t-1} for this frame: drop it. A copy is
            # swapped in (not mutated), so a saved state sharing the frame stays intact.
            self.prev = dataclasses.replace(self.prev, pmi=None)
        n = len(frame.nodes)
        ids = [int(x) for x in frame.nodes]
        if self.r is None:
            self.r = max(1, min(self.cfg.r, len(frame.landmarks)))
        timings["landmarks"] = self._tick() - start

        tick = self._tick()
        self.last_budget = {}
        # How often Eq. 6's loop hits its cap shows how much `centre_distances` matters.
        self.diagnostics = {"k": frame.k, "centre_loop_capped": int(frame.centre_capped)}
        if self.prev is None:
            dynamic, selected = np.ones(n, dtype=bool), np.zeros(n, dtype=bool)
        else:
            dynamic, selected = self._dynamic_mask(frame, nxt)
            if self.cfg.eq14_mode == "pmi":
                self.prev = dataclasses.replace(self.prev, pmi=None)
        timings["score"] = self._tick() - tick

        tick = self._tick()
        emb, phi_rows, psi_cols, updated = self._factorise(frame, dynamic)
        if self.prev is not None:
            self.diagnostics["n_landmark_only"] = int((updated & ~dynamic).sum())
        timings["cluster"] = self._tick() - tick

        tick = self._tick()
        if self.cfg.readout == "argmax":
            # Eq. 2: each row of C is on the simplex and its largest entry is the cluster.
            assigned = to_host(emb.argmax(axis=1))
        else:
            assigned, _ = bk.fit_kmeans(
                emb,
                min(frame.k, n),
                10,
                self._seed(frame.t, "readout"),
                self.cfg.kmeans_impl,
                self.lean,
            )
        labels = {ids[i]: int(c) for i, c in enumerate(assigned)}
        timings["readout"] = self._tick() - tick
        # History is updated only after the output for t exists.
        self.emb = {ids[i]: emb[i] for i in range(n)}
        self.phi, self.psi = phi_rows, psi_cols
        if not self._uses_history():
            self.history = None
        elif self.history is None or self.prev is None:
            self.history = frame.adj.copy()
        else:
            aligned = reindex(self.history, self.prev.nodes, frame.nodes)
            self.history = sc.ewma_update(aligned, frame.adj, self.cfg.ewma_gamma)
        self.labels = labels
        self.prev = frame
        return StepResult(
            labels=labels,
            updated_nodes=frozenset(ids[i] for i in np.flatnonzero(updated)),
            timings=timings,
            selected=frozenset(ids[i] for i in np.flatnonzero(selected)),
            diagnostics=dict(self.diagnostics),
            **self.last_budget,
        )

    def _selection_order(self, t: int, nodes: np.ndarray, scores: np.ndarray) -> np.ndarray:
        return np.lexsort((nodes, -scores))

    def _dynamic_mask(
        self, frame: _Frame, nxt: GraphSnapshot | None
    ) -> tuple[np.ndarray, np.ndarray]:
        """Dynamic nodes: every node without a stored embedding (mandatory) plus the
        top-scoring others, as many as the budget rule requests (`selected`)."""
        scores = to_host(self._scores(frame, nxt))
        nodes = frame.nodes
        mandatory = np.array([int(x) not in self.emb for x in nodes])
        self.last_scores = scores[~mandatory]
        budget = self.budget_rule.budget(self.last_scores, len(nodes), frame.t)
        selected = np.zeros(len(nodes), dtype=bool)
        order = self._selection_order(frame.t, nodes, scores)
        selected[[i for i in order if not mandatory[i]][: budget.requested]] = True
        self.last_budget = {
            "raw_candidates": budget.raw_candidates,
            "requested_budget": budget.requested,
            "actual_budget": int(selected.sum()),
            "cap_exception": bool(mandatory.sum() > self.cfg.max_fraction * len(nodes)),
        }
        self.diagnostics |= {"n_mandatory": int(mandatory.sum()), "n_selected": int(selected.sum())}
        self.diagnostics |= score_profile(self.last_scores)
        return mandatory | selected, selected

    def _scores(self, frame: _Frame, nxt: GraphSnapshot | None) -> np.ndarray:
        prev = self.prev
        assert prev is not None
        nodes = frame.nodes
        name = self.cfg.scorer
        if name == "eq14":
            # The t+1 frame is built first, before any adjacency is materialised, so
            # its PMI work never overlaps the three aligned adjacency matrices.
            if nxt is not None:
                self.ahead = self._frame(nxt, frame)
            ahead = self.ahead if nxt is not None else None
            return frame_scores(prev, frame, ahead, self.cfg.eq14_mode, self.lean)
        if self._uses_sparse_profile():
            return sparse_profile_scores(prev, frame, self.labels, prev.k)
        w_t, w_prev = frame.adj, prev.aligned_adj(nodes)
        if name == "random":
            return self._rng(frame.t, "score").random(len(nodes))
        assert self.history is not None
        one = sc.one_step(w_t, w_prev)
        ewma = sc.ewma_score(w_t, reindex(self.history, prev.nodes, nodes))
        if name == "one_step":
            return one
        if name == "ewma":
            return ewma
        prev_labels = np.array([self.labels.get(int(x), sc.UNKNOWN) for x in nodes])
        profile = sc.community_profile(w_t, w_prev, prev_labels, prev.k)
        if name == "profile":
            return profile
        return sc.combined([one, ewma, profile])

    def _factorise(self, frame: _Frame, dynamic: np.ndarray):
        """Landmark factorisation, then the separated factorisation of free rows."""
        cfg, r = self.cfg, self.r
        assert r is not None
        xp = self.xp
        m, lm = frame.pmi, frame.landmarks
        ids = [int(x) for x in frame.nodes]
        non = np.setdiff1d(np.arange(len(ids)), lm)
        n_u = len(lm)
        lm_d = self._dev(lm)

        # Landmark rows: fixed when the node is static and was a landmark before (Eq. 15).
        fixed = np.array([not dynamic[i] and ids[i] in self.phi for i in lm], dtype=bool)
        # A static node newly selected as a landmark has a stored embedding but no stored
        # Phi/Psi. "keep" fixes its Phi row to that embedding (C = Phi for landmarks) and
        # estimates only its Psi column (context); "reinit" (earlier behaviour)
        # re-initialises and re-optimises it, changing a static embedding.
        promoted = np.array(
            [not dynamic[i] and not fixed[row] and ids[i] in self.emb for row, i in enumerate(lm)],
            dtype=bool,
        )
        if cfg.promoted_landmarks == "reinit":
            promoted[:] = False
        rng = self._rng(frame.t, "landmark_init")
        phi = _row_normalise(self._arr(rng.random((n_u, r))))
        psi = self._arr(rng.random((r, n_u)))
        for row, i in enumerate(lm):
            node = ids[i]
            warm = cfg.landmark_init == "warm" and dynamic[i]
            if fixed[row] or (warm and node in self.phi):
                phi[row], psi[:, row] = self.phi[node], self.psi[node]
            elif promoted[row] or (warm and node in self.emb):
                phi[row] = self.emb[node]
        free = ~fixed
        phi_free = free & ~promoted
        free_d, phi_free_d = self._dev(free), self._dev(phi_free)
        old = [row for row, i in enumerate(lm) if free[row] and ids[i] in self.phi]
        old_phi = xp.stack([self.phi[ids[lm[row]]] for row in old]) if old else xp.empty((0, r))
        a = m[xp.ix_(lm_d, lm_d)]
        for _ in range(cfg.n_iter):
            if not free.any():
                break
            new_phi = phi * (a @ psi.T) / (phi @ psi @ psi.T + EPS)
            phi[phi_free_d] = _row_normalise(new_phi[phi_free_d])
            new_psi = psi * (phi.T @ a) / (phi.T @ phi @ psi + EPS)
            psi[:, free_d] = new_psi[:, free_d]

        # Non-landmark rows: dynamic rows are optimised via P, static rows keep C.
        if self.prev is not None:
            self.diagnostics["anchor_fraction"] = float(fixed.mean()) if n_u else float("nan")
            self.diagnostics["n_promoted_static"] = int(promoted.sum())
            # Work beyond re-estimated C rows: every non-fixed landmark's Psi column
            # (context) is estimated, including promoted static ones.
            self.diagnostics["n_psi_estimated"] = int(free.sum())
            self.diagnostics |= coordinate_agreement(
                old_phi, phi[self._dev(np.array(old, dtype=int))]
            )
        emb = xp.zeros((len(ids), r), dtype=phi.dtype)
        emb[lm_d] = phi
        dyn = non[dynamic[non]]
        static = non[~dynamic[non]]
        for i in static:
            emb[i] = self.emb[ids[i]]
        if len(non):
            self._separated(
                m, lm, non, dyn, emb, phi, psi, frame.k, self._rng(frame.t, "separated")
            )

        updated = dynamic.copy()
        updated[lm[phi_free]] = True
        phi_rows = {ids[i]: phi[row] for row, i in enumerate(lm)}
        psi_cols = {ids[i]: psi[:, row] for row, i in enumerate(lm)}
        return emb, phi_rows, psi_cols, updated

    def _separated(self, m, lm, non, dyn, emb, phi, psi, k, rng: np.random.Generator) -> None:
        """Eq. 10 (first-line form) and Eq. 13 by multiplicative updates; fills emb[dyn]."""
        cfg, xp, dev = self.cfg, self.xp, self._dev
        n_u = len(lm)
        lm_d, non_d, dyn_d = dev(lm), dev(non), dev(dyn)
        m_ln, m_nn = m[xp.ix_(lm_d, non_d)], m[xp.ix_(non_d, non_d)]
        m_dn, m_dl = m[xp.ix_(dyn_d, non_d)], m[xp.ix_(dyn_d, lm_d)]
        q = self._arr(rng.random((n_u, len(non))))
        noise = self._arr(rng.random((len(dyn), n_u)))
        # Our default starts P from the PMI rows; "random" follows the paper (Fig. 8A).
        p = _row_normalise(m_dl + 1e-3 * noise if cfg.p_init == "pmi" else noise)
        # Ours: the s subsets (and so the bi-clustering regulariser) cover dynamic rows
        # only. Section 4.1 splits all non-landmarks; frozen static rows then still shape
        # each subset's Laplacian, though only dynamic rows receive the penalty.
        whole = cfg.bcr_scope == "nonlandmarks"
        n_split = len(non) if whole else len(dyn)
        subsets = np.array_split(rng.permutation(n_split), max(1, min(cfg.s, n_split)))
        subsets_d = [dev(sub) for sub in subsets]
        is_dyn = np.isin(non, dyn)
        dyn_pos = np.flatnonzero(is_dyn)  # dynamic rows' positions in `non`
        sub_dyn = (
            [
                (dev(is_dyn[sub]), dev(np.searchsorted(dyn, non[sub][is_dyn[sub]])))
                for sub in subsets
            ]
            if whole
            else []
        )
        dyn_pos_d = dev(dyn_pos)
        # Eq. 10, first line: C = P Phi, H = Psi Q, so the landmark block is Phi Psi.
        # Second line ("m00"): the same products with Phi Psi replaced by M00 itself.
        phipsi = phi @ psi if cfg.eq10_form == "factors" else m[xp.ix_(lm_d, lm_d)]
        # Loop-invariant Gram matrices, hoisted (same operands, so identical results).
        gram_q = phipsi.T @ phipsi
        gram_p = phipsi @ phipsi.T
        x = xp.zeros((len(dyn), phi.shape[1]), dtype=phi.dtype)

        for it in range(cfg.n_iter):
            if len(dyn) and it % cfg.f_every == 0:
                c_dyn = p @ phi
                if whole:
                    emb[dyn_d] = c_dyn
                    c_all = emb[non_d]
                    for sub, sub_d, (keep, rows) in zip(subsets, subsets_d, sub_dyn, strict=True):
                        if len(sub) and len(rows):
                            x[rows] = biclustering_penalty(c_all[sub_d], k)[keep]
                else:
                    for sub, sub_d in zip(subsets, subsets_d, strict=True):
                        if len(sub):
                            x[sub_d] = biclustering_penalty(c_dyn[sub_d], k)
            if len(dyn):
                emb[dyn_d] = p @ phi
            c_non = emb[non_d]
            g1 = c_non @ psi
            if cfg.eq10_form == "m00" and len(dyn):
                # Second line of Eq. 10 for dynamic rows: C H = P M00 Q, so the row factor
                # is P M00 (not P Phi Psi). Static rows store only C, not P, so they keep
                # C Psi: a hybrid that follows from our stored state, not from the paper.
                g1[dyn_pos_d] = p @ phipsi
            q *= (g1.T @ m_nn + phipsi.T @ m_ln) / ((g1.T @ g1 + gram_q) @ q + EPS)
            if len(dyn):
                b1 = phipsi @ q
                numer = m_dn @ b1.T + m_dl @ phipsi.T
                denom = p @ (b1 @ b1.T + gram_p) + cfg.beta * x @ phi.T
                p = _row_normalise(p * numer / (denom + EPS))
        if len(dyn):
            emb[dyn_d] = p @ phi

    def get_state(self) -> dict[str, Any]:
        return {
            "seed": self.seed,
            "r": self.r,
            "prev": self.prev,
            "ahead": self.ahead,
            "emb": dict(self.emb),
            "phi": dict(self.phi),
            "psi": dict(self.psi),
            "labels": dict(self.labels),
            "history": self.history,
            "budget_history": list(self.budget_rule.history),
        }

    def set_state(self, state: dict[str, Any]) -> None:
        self.seed = state["seed"]
        self.r, self.prev, self.ahead = state["r"], state["prev"], state["ahead"]
        self.emb, self.phi, self.psi = dict(state["emb"]), dict(state["phi"]), dict(state["psi"])
        self.labels, self.history = dict(state["labels"]), state["history"]
        self.budget_rule.history.clear()
        self.budget_rule.history.extend(state["budget_history"])


class CausalDyGMF:
    """DyG-MF that never sees t+1: an `OnlineClusterer` with a causal scorer.

    With scorer "eq14" this is the paper's score with the t+1 terms dropped, as the
    paper itself does at the final snapshot.
    """

    def __init__(self, config: DyGMFConfig, seed: int, k_schedule: dict[int, int] | None = None):
        self.core = DyGMFCore(config, seed, k_schedule)

    def step(self, snapshot: GraphSnapshot) -> StepResult:
        return self.core.process(snapshot, None)

    def get_state(self) -> dict[str, Any]:
        return self.core.get_state()

    def set_state(self, state: dict[str, Any]) -> None:
        self.core.set_state(state)
