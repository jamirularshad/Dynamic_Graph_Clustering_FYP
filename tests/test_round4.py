"""Regression tests for the opt-in Birth-30K diagnostics."""

from dataclasses import replace

import numpy as np
import pytest

from dgc.data.synthetic import ScheduledEvent, SyntheticConfig, generate
from dgc.data.types import EvalAnnotations, GraphSnapshot
from dgc.methods import dygmf as d
from dgc.methods.lookahead import LookaheadAdapter
from dgc.runner.config import RunConfig, build_method
from dgc.runner.run import _selection, run_lookahead_sequence
from dgc.tracking.tracker import Tracker

DATA = SyntheticConfig(4, 15, 4, 0.5, 0.01, 0.1)
CONFIG = RunConfig("pilot", DATA, "dygmf_lookahead", 1, 101, 0.3, 1, 0.5)


@pytest.mark.parametrize("movers", [{4}, {2, 3, 4}])
def test_mover_oracle_keeps_budget_and_mandatory_nodes(movers, monkeypatch):
    before = {i: 0 for i in range(5)}
    after = {i: int(i in movers) for i in range(6)}
    ann = EvalAnnotations({0: before, 1: after})
    cfg = replace(CONFIG, method_params={"mover_oracle": True, "mu": 0.3})
    adapter = build_method(cfg, ann)
    assert isinstance(adapter, LookaheadAdapter)
    core = adapter.core
    core.emb = dict.fromkeys(before)
    # New node 5 has the highest score. Ties between 1 and 2 go to the lower ID.
    monkeypatch.setattr(core, "_scores", lambda *_: np.array([1, 3, 3, 2, 0, 9]))
    frame = d._Frame(1, np.arange(6), np.array([]), np.array([]), None)
    dynamic, selected = core._dynamic_mask(frame, None)
    assert set(np.flatnonzero(selected)) == ({1, 4} if len(movers) == 1 else {2, 3})
    assert dynamic[5] and dynamic.sum() == 3
    with pytest.raises(ValueError, match="lookahead"):
        build_method(replace(cfg, method="dygmf_causal"), ann)


@pytest.mark.parametrize(
    "params", [{"mover_oracle": True}, {"landmark_init": "warm"}, {"eq14_mode": "pmi"}]
)
def test_pilot_uses_fourth_input_for_third_output(params):
    snaps, ann = generate(DATA, 1)
    config = replace(CONFIG, method_params={"r": 6, "k_max": 6, "n_iter": 4} | params)

    def run(limit):
        return run_lookahead_sequence(
            build_method(config, ann), Tracker(0.3), snaps, ann, max_outputs=limit
        )

    pilot, full = run(3), run(None)
    assert [row["available_at"] for row in pilot.rows] == [1, 2, 3]
    assert pilot.predictions == {t: full.predictions[t] for t in range(3)}
    for row in pilot.rows[1:]:
        assert row["n_selected"] == 10
        assert row["n_changed"] == (
            row["n_movers_selected"] + row["n_missed_budget"] + row["n_missed_ranking"]
        )


def test_pmi_shift_aligns_both_axes_and_preserves_topology(monkeypatch):
    monkeypatch.setattr(d.bk, "BLOCK", 2)
    core = d.DyGMFCore(d.DyGMFConfig(), 1, k_schedule={0: 2, 1: 2, 2: 2})
    frames = []
    for t, nodes in enumerate([(2, 3, 5, 8), (1, 2, 3, 5), (1, 2, 5, 8)]):
        edges = frozenset(zip(nodes[:-1], nodes[1:], strict=True))
        snap = GraphSnapshot(t, frozenset(nodes), edges)
        frames.append(core._frame(snap, frames[-1] if frames else None))
    target = frames[1].nodes
    adj = [f.aligned_adj(target) for f in frames]
    pmi = [d.reindex(f.pmi, f.nodes, target) for f in frames]
    centres = [d.reindex(f.centres, f.nodes, target, rows=False) for f in frames]
    nearest = [c[d.sqdist(pmi[1], c).argmin(1)] for c in centres]
    residual = np.array(pmi) - nearest
    topology = ((adj[1] - np.mean(adj, axis=0)) ** 2).sum(1)
    shift = ((residual[1] - residual.mean(0)) ** 2).sum(1)
    assert np.allclose(d.frame_scores(*frames, "pmi", True), topology + shift)
    assert np.allclose(d.frame_scores(*frames, "topology", True), topology)


def test_warm_start_restores_both_factors_before_optimisation():
    snaps, _ = generate(DATA, 1)
    cfg = d.DyGMFConfig(r=4, landmark_init="warm", mu=1, landmark_fraction=1, n_iter=0)
    core = d.DyGMFCore(cfg, 1, k_schedule={0: 4, 1: 4})
    core.process(snaps[0], None)
    phi, psi = core.phi, core.psi
    result = core.process(snaps[1], None)
    assert result.selected == snaps[1].nodes
    assert all(np.array_equal(core.phi[i], phi[i]) for i in phi)
    assert all(np.array_equal(core.psi[i], psi[i]) for i in psi)


def test_zero_slots_count_only_common_labelled_movers():
    from dgc.methods.base import StepResult

    result = StepResult(labels={}, updated_nodes=frozenset({4}), actual_budget=0)
    row = _selection(result, {1: 1, 2: 0, 3: 0}, {1: 0, 2: 0, 4: 1})
    assert row["n_missed_budget"] == 1 and row["n_missed_ranking"] == 0
    assert row["sel_recall"] == 0 and np.isnan(row["sel_precision"])


def test_score_diagnostic_sparse_profile_matches_dense_scorer():
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).parents[1] / "scripts" / "cluster"))
    import score_diagnostic as sdg

    from dgc.methods import scores as sc

    snaps, _ = generate(DATA, 1)
    core = d.DyGMFCore(d.DyGMFConfig(r=4, k_max=6), 1)
    prev = core._frame(snaps[0], None)
    cur = core._frame(snaps[1], prev)
    labels = sdg.centre_labels(prev, False)
    known = np.array([labels.get(int(x), sc.UNKNOWN) for x in cur.nodes])
    dense = sc.community_profile(cur.adj, prev.aligned_adj(cur.nodes), known, prev.k)
    assert np.allclose(sdg.profile_scores(prev, cur, labels, prev.k), dense)


@pytest.mark.parametrize("dtype", ["float64", "float32"])
def test_sparse_profile_run_matches_dense_without_history(dtype, monkeypatch):
    # Exercise membership changes, births and deaths with the GPU's arithmetic
    # settings on the CPU. Dense scoring remains the reference implementation.
    data = replace(DATA, events=[ScheduledEvent(1, "birth"), ScheduledEvent(2, "death")])
    snaps, _ = generate(data, 1)
    cfg = d.DyGMFConfig(
        scorer="profile",
        r=8,
        k_max=8,
        n_iter=4,
        dtype=dtype,
        kmeans_impl="native",
        lean_memory=True,
        promoted_landmarks="keep",
    )
    dense = d.CausalDyGMF(cfg, seed=101)
    sparse = d.CausalDyGMF(replace(cfg, profile_sparse=True), seed=101)
    expected = []
    for snap in snaps:
        result = dense.step(snap)
        expected.append((result, dense.core.last_scores.copy()))

    def unexpected_dense(*args):
        pytest.fail("sparse profile materialised a dense scoring adjacency")

    monkeypatch.setattr(d._Frame, "adj", property(unexpected_dense))
    monkeypatch.setattr(d._Frame, "aligned_adj", unexpected_dense)
    for snap, (ref, scores) in zip(snaps, expected, strict=True):
        result = sparse.step(snap)
        assert np.array_equal(scores, sparse.core.last_scores)
        assert result.selected == ref.selected
        assert result.updated_nodes == ref.updated_nodes
        assert result.labels == ref.labels
        assert sparse.core.history is None
        assert sparse.core.ahead is None


def test_sparse_profile_alignment_with_unknown_and_isolated_nodes():
    from dgc.methods import scores as sc

    prev = d._Frame(0, np.array([1, 3, 4, 8]), np.array([0, 1]), np.array([1, 2]), None)
    cur = d._Frame(1, np.array([1, 2, 4, 8]), np.array([0, 1]), np.array([1, 2]), None)
    labels = {1: 0, 3: 1, 4: 1, 8: 0}
    known = np.array([0, sc.UNKNOWN, 1, 0])
    dense = sc.community_profile(cur.adj, prev.aligned_adj(cur.nodes), known, 2)
    assert np.array_equal(d.sparse_profile_scores(prev, cur, labels, 2), dense)


def test_causal_profile_task_is_appended_and_uses_full_sequence():
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).parents[1] / "scripts" / "cluster"))
    import repro_deviations as rd

    tasks = rd.tasks()
    assert tasks[10] == (1, 101, "ours")
    assert tasks[180] == (1, 101, "ours_mu1")
    assert tasks[220] == (1, 101, "ours_pmi_shift")
    assert tasks[230] == (1, 101, "ours_causal_profile")
    config = rd.config_for(*tasks[230])
    assert config["method"] == "dygmf_causal"
    assert "lookahead_outputs" not in config
    assert config["method_params"] == rd.OURS | {"scorer": "profile"}
    assert 230 not in rd.stage_b()


def test_birth30k_confirmation_order_matches_fixed_protocol():
    import sys
    from pathlib import Path

    cluster = Path(__file__).parents[1] / "scripts" / "cluster"
    sys.path.insert(0, str(cluster))
    import repro_deviations as rd

    order = list(map(int, (cluster / "bd30k_confirmation_order.txt").read_text().split()))
    assert order == [232, 242, 252, 182, 234, 244, 254, 184, 236, 246, 256, 186, 238, 248, 258, 188]
    variants = ("ours_causal_profile", "ours_causal_eq14", "ours_causal_random", "ours_mu1")
    expected = [(data, 101, variant) for data in (2, 3, 4, 5) for variant in variants]
    assert [rd.tasks()[i] for i in order] == expected
    for data, algo, variant in expected:
        config = rd.config_for(data, algo, variant)
        assert "lookahead_outputs" not in config
        if variant == "ours_mu1":
            assert config["method"] == "dygmf_lookahead"
            assert config["method_params"] == rd.OURS | {"mu": 1.0}
        else:
            assert config["method"] == "dygmf_causal"
            assert config["method_params"] == rd.OURS | {
                "scorer": variant.removeprefix("ours_causal_")
            }


def test_score_bench_profile_ignores_reference_and_future(monkeypatch):
    """Audit the actual diagnostic: capture profile scores before evaluation."""
    import sys
    from pathlib import Path

    from scipy.spatial.distance import jensenshannon

    sys.path.insert(0, str(Path(__file__).parents[1] / "scripts" / "cluster"))
    import score_diagnostic as sdg

    snaps, ann = generate(replace(DATA, events=[ScheduledEvent(1, "birth")]), 1)
    cfg = d.DyGMFConfig(r=8, k_max=8, kmeans_impl="native", dtype="float32", lean_memory=True)
    original = sdg.profile_scores
    captured = []

    def checked(prev, cur, labels, k):
        scores = original(prev, cur, labels, k)

        # Independently count neighbours by community directly from the edges.
        def counts(frame):
            active = set(cur.nodes.tolist())
            result = {node: np.zeros(k + 2) for node in active}
            for a, b in zip(frame.nodes[frame.u], frame.nodes[frame.v], strict=True):
                if a in active and b in active:
                    result[a][labels.get(b, k)] += 1
                    result[b][labels.get(a, k)] += 1
            for value in result.values():
                if not value.sum():
                    value[-1] = 1
            return np.stack([result[n] for n in cur.nodes])

        ref = jensenshannon(counts(prev), counts(cur), base=2, axis=1) ** 2
        assert np.allclose(scores, ref, atol=1e-12)
        captured.append((dict(labels), scores.copy()))
        return scores

    monkeypatch.setattr(sdg, "profile_scores", checked)

    def first_transition(sequence, annotations):
        captured.clear()
        rows = list(sdg.compare(sequence, annotations, d.DyGMFCore(cfg, 101), outputs=2))
        assert len(captured) == 2  # profile, then the reference-label diagnostic
        assert all(r["t"] == 1 for r in rows)
        return captured[0], captured[1]

    normal, oracle = first_transition(snaps, ann)
    audited = list(sdg.compare(snaps, ann, d.DyGMFCore(cfg, 101), outputs=2, audit=True))
    assert {r["mode"] for r in audited} >= {"low_degree", "degree_change", "shuffled_profile"}
    # Change both previous and current reference labels and replace the future graph.
    rng = np.random.default_rng(777)
    scrambled = EvalAnnotations(
        {t: {n: int(rng.integers(4)) for n in p} for t, p in ann.labels.items()}
    )
    alternative = snaps[:2] + [replace(snaps[2], edges=frozenset())]
    perturbed, perturbed_oracle = first_transition(alternative, scrambled)
    assert normal[0] == perturbed[0]
    assert np.array_equal(normal[1], perturbed[1])
    assert oracle[0] != perturbed_oracle[0]
