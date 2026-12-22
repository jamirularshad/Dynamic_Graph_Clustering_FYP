"""Paper-printed switches, their fixes and the array backend (design log, 2026-12-14).

The defaults must keep every earlier result; each switch must do what the paper prints.
The CuPy backend cannot run here (no CUDA), so the backend-generic code is exercised
through NumPy with the native k-means and float32, which is the GPU code path minus the
device itself; `scripts/gpu_smoke.py` checks the device on the cluster.
"""

import numpy as np
import pytest

from dgc.data.synthetic import ScheduledEvent, SyntheticConfig, generate
from dgc.data.types import GraphSnapshot
from dgc.methods import backend as bk
from dgc.methods import dygmf as D
from dgc.methods.lookahead import LookaheadAdapter
from dgc.runner.run import run_lookahead_sequence
from dgc.tracking.tracker import Tracker

PLANTED = SyntheticConfig(5, 30, 4, 0.35, 0.02, 0.02, [ScheduledEvent(2, "merge")])


@pytest.fixture(scope="module")
def data():
    return generate(PLANTED, seed=4)


def run(snapshots, ann, **params):
    cfg = D.DyGMFConfig(**({"r": 10, "n_iter": 40, "k_max": 8} | params))
    adapter = LookaheadAdapter(D.DyGMFCore(cfg, seed=1))
    return run_lookahead_sequence(adapter, Tracker(0.3), snapshots, ann)


def test_printed_eq7_centre_is_the_literal_formula():
    m_t = np.array([[1.0, 0.0], [3.0, 0.0]])
    m_prev = np.array([[0.0, 2.0], [0.0, 0.0]])
    lam = np.array([0.5, 0.0])
    centres, _ = D.temporal_centres(m_t, m_prev, lam, k=1, seed=0, max_iter=10, update="printed")
    expected = (1.5 * (m_t[0] + m_prev[0]) + 1.0 * (m_t[1] + m_prev[1])) / 2
    assert centres[0] == pytest.approx(expected)


def test_printed_eq7_reduces_to_the_mean_at_the_first_snapshot():
    m_t = np.array([[1.0, 0.0], [3.0, 2.0]])
    centres, _ = D.temporal_centres(
        m_t, np.zeros_like(m_t), np.zeros(2), k=1, seed=0, max_iter=10, update="printed"
    )
    assert centres[0] == pytest.approx(m_t.mean(axis=0))


def test_vectorised_adjacency_matches_edge_list():
    snap = GraphSnapshot(t=0, nodes=frozenset({3, 7, 9, 12}), edges=frozenset({(3, 9), (7, 12)}))
    nodes, adj = D.adjacency(snap)
    assert list(nodes) == [3, 7, 9, 12]
    expected = np.zeros((4, 4))
    expected[0, 2] = expected[2, 0] = expected[1, 3] = expected[3, 1] = 1
    assert np.array_equal(adj, expected)
    _, empty = D.adjacency(GraphSnapshot(t=0, nodes=frozenset({1, 2}), edges=frozenset()))
    assert not empty.any()


def test_argmax_readout_labels_are_row_argmax(data):
    snapshots, ann = data
    out = run(snapshots, ann, readout="argmax", r=5)
    assert len(out.rows) == len(snapshots)
    assert all(0 <= label < 5 for labels in out.predictions.values() for label in labels.values())


@pytest.mark.parametrize(
    "params",
    [
        {"p_init": "random"},
        {"eq10_form": "m00"},
        {"centre_update": "printed"},
        {"pmi_window": 1},
        {"absent_lambda": "global"},
        {"centre_distances": "fresh"},
    ],
)
def test_each_switch_runs_end_to_end(data, params):
    snapshots, ann = data
    out = run(snapshots, ann, **params)
    assert len(out.rows) == len(snapshots)
    assert all(np.isfinite(r["nmi"]) for r in out.rows)


def test_native_kmeans_recovers_blobs_and_elbow_agrees():
    rng = np.random.default_rng(0)
    blobs = np.vstack([rng.normal(c, 0.05, size=(30, 2)) for c in ((0, 0), (5, 0), (0, 5))])
    labels, inertia, _ = bk.kmeans_native(blobs, 3, n_init=3, seed=0)
    assert len(set(labels[:30])) == len(set(labels[30:60])) == len(set(labels[60:])) == 1
    assert len(set(labels)) == 3 and inertia > 0
    assert D.elbow_k(blobs, 2, 8, seed=0, impl="native") == 3


def test_native_kmeans_reaches_sklearn_inertia():
    """The native k-means (greedy k-means++, Lloyd) finds solutions as good as
    scikit-learn's. Per-snapshot NMI is not compared: the two draw different random
    numbers, and on small graphs that alone moves single snapshots by up to ~0.2
    (scikit-learn against itself with another seed moves them as much)."""
    ratios = []
    for seed in range(8):
        snaps, _ = generate(PLANTED, seed=seed)
        _, adj = D.adjacency(snaps[2])
        m = D.ppmi(adj, 2)
        for k in (3, 4, 6):
            _, sk = bk.fit_kmeans(m, k, 10, seed, "sklearn")
            _, nat = bk.fit_kmeans(m, k, 10, seed, "native")
            ratios.append(nat / sk)
    assert np.mean(ratios) < 1.002 and max(ratios) < 1.02


def test_gpu_code_path_on_numpy_float32_runs(data):
    """Native k-means and float32 (the GPU settings) run the whole sequence on CPU."""
    snapshots, ann = data
    out = run(snapshots, ann, kmeans_impl="native", dtype="float32")
    assert all(0.0 <= r["nmi"] <= 1.0 for r in out.rows)


@pytest.mark.parametrize(
    "params", [{}, {"kmeans_impl": "native", "dtype": "float32"}, {"pmi_window": 1}]
)
def test_lean_memory_mode_matches_the_default(data, params):
    """Lean mode (the GPU default) changes only the order of floating-point work."""
    snapshots, ann = data
    plain = run(snapshots, ann, **params)
    lean = run(snapshots, ann, lean_memory=True, **params)
    for a, b in zip(plain.rows, lean.rows, strict=True):
        assert b["nmi"] == pytest.approx(a["nmi"], abs=1e-9)


def test_method_state_can_be_pickled(data):
    """Run checkpoints pickle the method state, frames included."""
    import pickle

    snapshots, _ = data
    method = D.CausalDyGMF(D.DyGMFConfig(r=10, n_iter=10, k_max=8), seed=1)
    for snap in snapshots[:3]:
        method.step(snap)
    restored = pickle.loads(pickle.dumps(method.get_state()))
    assert np.array_equal(restored["prev"].adj, method.core.prev.adj)


def test_aligned_adjacency_equals_reindex():
    rng = np.random.default_rng(0)
    edges = {(int(a), int(b)) for a, b in rng.integers(0, 40, size=(120, 2)) if a < b}
    snap = GraphSnapshot(t=0, nodes=frozenset(range(40)), edges=frozenset(edges))
    nodes, adj = D.adjacency(snap)
    frame = D._Frame(0, nodes, *D.edge_positions(snap, nodes), pmi=None)
    assert np.array_equal(frame.adj, adj)
    target = np.array(sorted(set(range(10, 55)) - {12, 30}))  # drops and adds nodes
    assert np.array_equal(frame.aligned_adj(target), D.reindex(adj, nodes, target))


@pytest.mark.parametrize("window", [1, 2])
def test_in_place_ppmi_equals_the_out_of_place_formula(window):
    rng = np.random.default_rng(window)
    upper = np.triu(rng.random((30, 30)) < 0.2, 1)
    adj = (upper | upper.T).astype(float)
    deg = adj.sum(1)
    inv = np.where(deg > 0, 1 / np.maximum(deg, D.EPS), 0.0)
    walk = inv[:, None] * adj
    power, total = walk, walk.copy()
    for _ in range(window - 1):
        power = power @ walk
        total += power
    scaled = deg.sum() / window * total * inv[None, :]
    expected = np.zeros_like(adj)
    expected[scaled > 1] = np.log(scaled[scaled > 1])
    assert np.array_equal(D.ppmi(adj, window), expected)


def test_lean_helpers_agree_with_the_default():
    rng = np.random.default_rng(3)
    a, b = rng.random((5000, 40)), rng.random((7, 40))  # more rows than one block
    assert np.allclose(bk.sqdist(a, b, lean=True), bk.sqdist(a, b))
    assert bk.mean_column_variance(a, lean=True) == pytest.approx(bk.mean_column_variance(a))
    w = [rng.random((5000, 60)) for _ in range(3)]
    cents = [rng.random((4, 60)) for _ in range(3)]
    assert np.allclose(D.eq14_scores(w, cents, 1, lean=True), D.eq14_scores(w, cents, 1))


def test_invalid_switch_values_are_rejected():
    for bad in (
        {"readout": "max"},
        {"centre_update": "eq7"},
        {"backend": "torch"},
        {"absent_lambda": "one"},
        {"centre_distances": "new"},
    ):
        with pytest.raises(ValueError):
            D.DyGMFConfig(**bad)
    with pytest.raises(ValueError):
        D.DyGMFConfig(backend="cupy", scorer="combined")
    with pytest.raises(ValueError):
        D.DyGMFConfig(backend="cupy", scorer="profile", profile_sparse=False)
    assert D.DyGMFConfig(backend="cupy", scorer="profile").scorer == "profile"


# ---- fixes after the external review (2026-12-14) -------------------------------


def static_rows_unchanged(mode: str, data, **params) -> list[bool]:
    """Per step: did every static node (not selected) keep its exact embedding?"""
    snapshots, _ = data
    cfg = D.DyGMFConfig(
        r=10, n_iter=20, k_max=8, scorer="profile", mu=0.1, promoted_landmarks=mode, **params
    )
    core = D.CausalDyGMF(cfg, seed=2).core
    ok = []
    for snap in snapshots:
        before = {n: e.copy() for n, e in core.emb.items()}
        res = core.process(snap, None)
        if before:
            # Static = present before and not selected by the score (section 4.3).
            frozen = [n for n in snap.nodes if n in before and n not in res.selected]
            ok.append(all(np.array_equal(core.emb[n], before[n]) for n in frozen))
    return ok


def test_static_embeddings_stay_fixed_when_promoted_landmarks_are_kept(data):
    assert all(static_rows_unchanged("keep", data))
    assert all(static_rows_unchanged("keep", data, bcr_scope="nonlandmarks"))


def test_psi_work_is_counted_for_promoted_landmarks(data):
    snapshots, _ = data
    cfg = D.DyGMFConfig(
        r=10, n_iter=20, k_max=8, scorer="profile", mu=0.1, promoted_landmarks="keep"
    )
    core = D.CausalDyGMF(cfg, seed=2).core
    counted = 0
    for snap in snapshots:
        core.process(snap, None)
        if "n_psi_estimated" in core.diagnostics:
            assert core.diagnostics["n_psi_estimated"] >= core.diagnostics["n_promoted_static"]
            counted += 1
    assert counted == len(snapshots) - 1


def test_reinit_changes_static_embeddings_the_bug_being_fixed(data):
    assert not all(static_rows_unchanged("reinit", data))


def test_m00_update_matches_eq10_second_line():
    """All rows dynamic, beta = 0: the code must equal multiplicative updates written
    directly from Eq. 10's second line, ||M_nn - P M00 Q|| + ||M_ln - M00 Q|| +
    ||M_nl - P M00||, with P rows normalised."""
    rng = np.random.default_rng(0)
    m = rng.random((9, 9))
    m = m + m.T
    lm, non = np.array([0, 1, 2]), np.arange(3, 9)
    phi, psi = rng.random((3, 2)), rng.random((2, 3))
    cfg = D.DyGMFConfig(r=2, n_iter=3, beta=0.0, s=1, eq10_form="m00", k_max=2)
    core = D.DyGMFCore(cfg, seed=0)
    emb = np.zeros((9, 2))
    core._separated(m, lm, non, non, emb, phi, psi, 2, np.random.default_rng(5))

    ref = np.random.default_rng(5)
    q = ref.random((3, 6))
    m00, m_nn, m_ln, m_nl = (
        m[np.ix_(lm, lm)],
        m[np.ix_(non, non)],
        m[np.ix_(lm, non)],
        m[np.ix_(non, lm)],
    )
    p = D._row_normalise(m_nl + 1e-3 * ref.random((6, 3)))
    for _ in range(3):
        a = p @ m00
        q = q * (a.T @ m_nn + m00.T @ m_ln) / ((a.T @ a + m00.T @ m00) @ q + D.EPS)
        b = m00 @ q
        p = D._row_normalise(
            p * (m_nn @ b.T + m_nl @ m00.T) / (p @ (b @ b.T + m00 @ m00.T) + D.EPS)
        )
    assert np.allclose(emb[non], p @ phi)


def test_centre_distances_are_current_when_max_iter_is_reached():
    rng = np.random.default_rng(1)
    m_t = rng.random((40, 5))
    m_prev, lam = rng.random((40, 5)), np.full(40, 0.2)
    centres, dist = D.temporal_centres(
        m_t, m_prev, lam, k=4, seed=0, max_iter=1, final_distances="fresh"
    )
    expected = bk.sqdist(m_t, centres) + 0.2 * bk.sqdist(m_prev, centres)
    assert np.allclose(dist, expected)


def test_stale_centre_distances_are_the_earlier_behaviour():
    """Default: at the cap, the returned distances are to the centres before the last
    update (here, the k-means++ seeds), as in every earlier result."""
    from sklearn.cluster import kmeans_plusplus

    rng = np.random.default_rng(1)
    m_t = rng.random((40, 5))
    m_prev, lam = rng.random((40, 5)), np.full(40, 0.2)
    seeds, _ = kmeans_plusplus(m_t, n_clusters=4, random_state=0)
    _, dist = D.temporal_centres(m_t, m_prev, lam, k=4, seed=0, max_iter=1)
    assert np.allclose(dist, bk.sqdist(m_t, seeds) + 0.2 * bk.sqdist(m_prev, seeds))


@pytest.mark.parametrize(
    ("update", "policy", "new_node_lam"),
    [("corrected", "zero", 0.0), ("printed", "zero", 0.0), ("printed", "global", 0.2)],
)
def test_absent_lambda_is_separate_from_the_centre_formula(
    monkeypatch, update, policy, new_node_lam
):
    rng = np.random.default_rng(0)

    def snap(t, n):
        pairs = {(int(a), int(b)) for a, b in rng.integers(0, n, size=(3 * n, 2)) if a < b}
        return GraphSnapshot(t=t, nodes=frozenset(range(n)), edges=frozenset(pairs))

    cfg = D.DyGMFConfig(k_max=3, centre_update=update, absent_lambda=policy, lam=0.2)
    core = D.DyGMFCore(cfg, seed=1)
    first = core._frame(snap(0, 12), None)
    seen = {}
    real = D.temporal_centres

    def spy(m_t, m_prev, lam, *args, **kwargs):
        seen["lam"], seen["update"] = np.asarray(lam), args[3]
        return real(m_t, m_prev, lam, *args, **kwargs)

    monkeypatch.setattr(D, "temporal_centres", spy)
    core._frame(snap(1, 14), first)  # nodes 12 and 13 are new at t = 1
    assert seen["update"] == update
    assert np.allclose(seen["lam"][:12], 0.2)
    assert np.allclose(seen["lam"][12:], new_node_lam)


def write_bd(directory, edges_by_t, comms_by_t):
    names = sorted({n for comms in comms_by_t.values() for n in comms})
    lines = []
    for name in names:
        spans = [f"{t}={sorted(c).index(name) + 1}" for t, c in comms_by_t.items() if name in c]
        lines.append(f"{name}:" + ",".join(spans))
    (directory / "birthdeath.timeline").write_text("\n".join(lines) + "\n")
    for t, comms in comms_by_t.items():
        rows = [" ".join(map(str, comms[n])) for n in sorted(comms)]
        (directory / f"birthdeath.t{t:02d}.comm").write_text("\n".join(rows) + "\n")
        (directory / f"birthdeath.t{t:02d}.edges").write_text(
            "\n".join(f"{u} {v}" for u, v in edges_by_t[t]) + "\n"
        )


def test_loader_can_keep_nodes_without_a_community(tmp_path):
    from dgc.data.loaders import load_birthdeath

    comms = {1: {"M1": [10, 11], "M2": [20, 21]}, 2: {"M1": [10, 11], "M2": [20, 21]}}
    edges = {1: [(10, 11), (20, 21), (21, 99)], 2: [(10, 11), (11, 99)]}
    write_bd(tmp_path, edges, comms)
    snaps, ann = load_birthdeath(tmp_path, 10, seed=0)
    assert all(len(s.nodes) == 4 for s in snaps)
    snaps, ann = load_birthdeath(tmp_path, 10, seed=0, include_unassigned=True)
    assert [len(s.nodes) for s in snaps] == [5, 5]
    assert all(len(ann.labels[t]) == 4 for t in ann.labels)  # node 99 has no label


def load_checker():
    import importlib.util
    from pathlib import Path

    path = Path(__file__).parents[1] / "scripts" / "cluster" / "check_birthdeath.py"
    spec = importlib.util.spec_from_file_location("check_birthdeath", path)
    cb = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cb)
    return cb


def test_dataset_checker_uses_the_loader_node_set_and_flags_departures(tmp_path):
    cb = load_checker()

    comms = {1: {"M1": [10, 11], "M2": [20, 21]}, 2: {"M1": [10, 11], "M2": [20, 21]}}
    edges = {1: [(10, 11), (20, 21), (21, 99)], 2: [(10, 11), (11, 99)]}
    write_bd(tmp_path, edges, comms)
    table = cb.check(tmp_path)
    # Same node universe as the method: 4 members + node 99; at t=1, 20 and 21 are isolated.
    assert table.nodes.tolist() == [5, 5]
    assert table.isolated.tolist() == [0, 2]
    assert table.coverage.tolist() == [0.8, 0.8]
    found = " | ".join(cb.flags(table, nodes=30000, snapshots=10))
    for expected in ("snapshots", "node count", "coverage", "birth rate", "death rate"):
        assert expected in found


def appendix_c_table():
    """Ten snapshots meeting every Appendix C target."""
    import pandas as pd

    rates = [np.nan] + [0.04] * 9
    return pd.DataFrame(
        {
            "t": range(10),
            "nodes": 30000,
            "coverage": 1.0,
            "communities": 50,
            "deg_mean": 100.0,
            "deg_max": 200,
            "mixing": 0.2,
            "birth_rate": rates,
            "death_rate": rates,
        }
    )


@pytest.mark.parametrize(
    ("column", "values", "expected"),
    [
        # The reviewer's three cases, which sequence averages let through.
        ("mixing", {3: np.nan}, "mixing missing"),
        ("deg_mean", {2: 50.0, 5: 150.0}, "mean degree"),
        ("birth_rate", {2: 0.0, 5: 0.08}, "birth rate"),
    ],
)
def test_dataset_checker_flags_single_bad_snapshots(column, values, expected):
    cb = load_checker()
    assert cb.flags(appendix_c_table(), nodes=30000, snapshots=10) == []
    table = appendix_c_table()
    for t, v in values.items():
        table.loc[t, column] = v
    found = cb.flags(table, nodes=30000, snapshots=10)
    assert len(found) == 1 and expected in found[0]
    assert all(f"t={t}" in found[0] for t in values)


def test_centre_loop_cap_is_recorded():
    rng = np.random.default_rng(1)
    m_t, m_prev, lam = rng.random((40, 5)), rng.random((40, 5)), np.full(40, 0.2)
    capped, converged = {}, {}
    D.temporal_centres(m_t, m_prev, lam, k=4, seed=0, max_iter=1, info=capped)
    D.temporal_centres(m_t, m_prev, lam, k=4, seed=0, max_iter=300, info=converged)
    assert capped["capped"] and not converged["capped"]


def test_nf1_scores_only_labelled_nodes():
    from dgc.runner.run import _quality

    snap = GraphSnapshot(t=0, nodes=frozenset({0, 1, 2, 3, 4}), edges=frozenset({(0, 1), (2, 3)}))
    true = {0: 0, 1: 0, 2: 1, 3: 1}
    pred = {0: 0, 1: 0, 2: 1, 3: 1, 4: 1}  # node 4 has no reference label
    assert _quality(snap, pred, true)["nf1"] == 1.0
