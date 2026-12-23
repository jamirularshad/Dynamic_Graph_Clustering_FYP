# Design log

Decisions, paper/code deviations and interpretations, newest last. Each entry is dated.

## 2026-10-10: DyG-MF source audit (Week 1, step 1)

**Source:** https://github.com/Clearloveyuan/DyG-MF at commit `cb25db878b9435b836ae13fda2527af712fabbee` (15 Oct 2024), cloned into `external/DyG-MF` (gitignored).
**Paper:** Li et al., *Revisiting Dynamic Graph Clustering via Matrix Factorization*, WWW 2025, DOI 10.1145/3696410.3714646.

### Repository contents
- `Algorithm/esP.m` (3,642 lines): first snapshot. The node set minus landmarks is split into 50 hard-coded blocks, with each block's code written out by hand.
- `Algorithm/dyesP.m` (112 lines): later snapshots, including the selective update.
- `Algorithm/select1.m`: landmark selection, combining a KMM multiple-means initialisation with a degree-ordered greedy pick of mutually non-adjacent nodes.
- Helpers: `KMM.m`, `CSBG.m`, `ConstructA_NP.m`, `svd2uv.m`, `eig1.m`, `EProjSimplex_new.m`, `gen_nn_distanceA.m`, `meanInd.m`, `sqdist.m`, `struG2la.m`, `ClusteringMeasure.m` (ACC and NMI via Hungarian matching) and `NMI.m`.
- `Initialization/Initialize.p`, `Initialize2.p`, `Initialize3.p`: **MATLAB P-code**, which is encrypted and cannot be read.
- `Dirth-Death/`: one generated benchmark (birth/death), 10 snapshots, about 100k nodes, about 1.9M edge lines per snapshot, 499 communities of 200–400 nodes, plus a Linux x86-64 generator binary (`bench_birthdeath`).
- `Datasets/` holds only a placeholder file. There is no driver script, no parameter file and no PMI routine.

### Findings
| # | Finding | Evidence | Consequence |
|---|---|---|---|
| F1 | All three initialisation routines are P-code. | `file Initialization/*.p` → data; called at `esP.m:450`, `esP.m:489…` and `dyesP.m:73` | GNU Octave cannot execute P-code. MATLAB can run them only if the P-code version is compatible (repo says MATLAB 2023). We cannot read them to port them. |
| F2 | **The initialisers receive ground-truth labels.** | `Initialize(landmark, real1, h1, KK, label1)`, `Initialize2(..., real1)`, `Initialize3(landmark, real2, KK)` | We cannot inspect how the labels are used. The released pipeline therefore cannot be shown to be label-free, which must be stated in E1. |
| F3 | **Selection uses ground-truth changed nodes.** | `dyesP.m:12–19`: `b = find(realde~=0)`; truly changed nodes ranked below position 30 are appended to `ldmark` | The released selective update is not purely score-based. A faithful port must expose this, and our variants must not inherit it. |
| F4 | The change score uses the next snapshot A3. | `dyesP.m:4`: `CA = (0.64*A2 + 0.36*(A1+A3))./3`; `delta(i) = ‖A2(i,:) − CA(i,:)‖₂` | This confirms the lookahead that RQ1 removes. The score is computed on raw adjacency A, not the PMI matrix. The weights (0.64, 0.36, /3) must be checked against paper §4.3. |
| F5 | `PMI` is called but not defined. | `dyesP.m:3`: `M2 = PMI(A2,2)`; there is no PMI definition in the repo | `dyesP.m` errors as released. The PMI window and normalisation must come from the paper. |
| F6 | `n3` is undefined in `dyesP.m`. | `dyesP.m:106`: `Whole(ldmark,:) = WW1(n3+1:n3+KK,:)` | `dyesP.m` errors as released. In `esP.m`, `n3` is an output of `Initialize`, which is P-code. |
| F7 | `dyesP` never assigns its outputs `n2` and `aa1`. | `dyesP.m:109–110`: `kmeans` and `NMI` are commented out | The final clustering step and its settings (k, replicates) are unspecified for later snapshots. |
| F8 | `esP` drops the remainder nodes. | `hn = hnn − rem(hnn,50)`; blocks cover rows 1..hn only | Up to 49 non-landmark nodes get zero rows in `Whole`, and the row normalisation `Whole./sum(Whole,2)` then gives NaN. |
| F9 | The dynamic budget is a count, not a fraction. | `dyesP.m:16`: `ldmark = [bb(1:KK,:); b(add)]` | The paper's 16% setting must be mapped to KK. The actual budget is KK plus the ground-truth additions (F3). |
| F10 | `select1` adds the missing paths `KMM/` and `KMM/funs`. | `select1.m:10–11` | This is harmless because the KMM files are in `Algorithm/`, but it shows the repo is not a runnable snapshot. |

### Verdict on reproduction feasibility
- **The released code cannot be run as an end-to-end reference** in Octave (F1) or in MATLAB without fixes (F5, F6, F7). It is also not label-free (F2, F3).
- I did not install Octave, because it cannot execute the P-code initialisers.
- **Implication for Week 2:** E1 cannot be a "public-code reproduction". Following report §6, it becomes a **paper-based reimplementation**, using the public `.m` code as a structural guide, with these rules:
  - Every gap (PMI, initialisation, final clustering, n3 bookkeeping) is filled with one transparent, label-free replacement, documented here and used by every variant.
  - The ground-truth paths (F2, F3) are left out of the faithful port. The E1 deviation record says so explicitly.
  - The only published numbers to compare against are the paper's reported NMI and NF1.
- **Open question:** do we have MATLAB access? MATLAB could show whether the P-code runs at all. Even so, F2, F3, F5 and F6 mean a MATLAB run would not be a clean label-free reference. MATLAB is therefore useful but not decisive.

### Benchmark note
The birth/death benchmark (about 100k nodes and 2M edges per snapshot) is too large for early parity and debugging. Week 2 will use our own small planted sequences for parity, and use the birth/death benchmark (possibly subsampled, documented here) only for the published-number comparison.

## 2026-10-10: Week 1 implementation decisions

- **NF1 definition.** Ported from CDLIB's `cdlib/evaluation/internal/NF1.py` (Rossetti, Pappalardo & Rinzivillo, 2016), checked against the source on 2026-10-10. Quirks kept on purpose:
  - Each per-match F1 is rounded to 2 decimals before averaging.
  - Ties produce multiple matches.
  - A node counts only the first time it is seen.
  - redundancy = predicted communities / matched reference communities.
  - With no matches, CDLIB raises an error; we return 0.0 instead.
  - **Still to confirm:** that the DyG-MF paper's NF1 is this definition, by checking its citation.
- **NMI.** scikit-learn with arithmetic-mean normalisation. DyG-MF's `NMI.m` may normalise differently (to check in Week 2 against `ClusteringMeasure.m`).
- **Ground truth separated from method input.** `GraphSnapshot` carries no labels; `EvalAnnotations` goes only to evaluation. `tests/test_online.py` scrambles evaluation labels and asserts predictions are unchanged.
- **Method interface.** A single `step(GraphSnapshot)` call; the first call initialises the method. A separate `init` was not needed for Louvain (YAGNI). DyG-MF's first-snapshot path (esP) can sit behind the same call in Week 2.
- **Tracker.**
  - Jaccard threshold 0.3 on a many-to-many overlap graph. Each connected component is classified by (#old, #new) communities. Many-to-many components become `complex`, reported separately from the five tracked classes.
  - Continuations keep their identity; merges, splits and births get fresh identities.
  - A two-way split of equal halves gives a Jaccard of 0.5 per link, so the 0.3 threshold leaves a margin.
- **Event matching.**
  - A match needs the same kind, a delay between 0 and the tolerance, and a Jaccard overlap of involved nodes (before ∪ after) of at least `min_overlap`.
  - Matching is one-to-one and greedy, by smallest delay, then largest overlap.
  - Precision, recall and F1 are None when undefined.
- **Determinism.** Louvain's seed for snapshot t is derived from (algo_seed, t), so output at t is independent of the rest of the sequence.
- **First smoke observation (e0_smoke, seeds 1/1).** Louvain kept a planted 28-node community whole for two snapshots after it was split (t=5 → detected at t=7). With tolerance 1 this counts as a missed split. This is a genuine detection delay of the baseline, not a tracker error, and it is visible as an NF1 dip at t=5–6.

## 2026-10-11: DyG-MF paper audit against the released code (Week 2, step 1)

**Source:** arXiv:2502.06117v1 (10 Feb 2025), the WWW '25 version, supplied by the user.

### Metric definitions (resolves the Week 1 open items)
- **NMI:** the paper cites Danon et al. (2005) [8]. The code's `NMI.m` computes −2·Σ n_ij log(n_ij N / n_i n_j) / (Σ n_i log(n_i/N) + Σ n_j log(n_j/N)) = 2I / (H₁ + H₂), which is **arithmetic normalisation**. This matches our scikit-learn setting.
  - `ClusteringMeasure.m` instead uses I / max(H₁, H₂) after Hungarian matching. It is not the one wired into `dyesP`.
  - `NMI.m` assumes the reference labels are 1..k (`rows = max(r_labels)`), so reference labels must be remapped before comparing.
- **NF1:** the paper cites Rossetti, RDyn (2017) [49], which is the same reference CDLIB's NF1 cites. This confirms our Week 1 port.

### Paper vs code vs our plan
| # | Component | Paper | Released code | Consequence |
|---|---|---|---|---|
| P1 | PMI | §3: m_ij = log(w_ij Σ_k d_k / (d_i d_j)) | `PMI(A2,2)` is called but not defined (F5); the second argument suggests a window of 2 | The paper's formula is −∞ wherever w_ij = 0, yet NMF needs a non-negative target. Following Qiu et al. [47] (NetMF), use shifted positive PMI: max(m_ij, 0). |
| P2 | Landmark centres, Eq. 7 | θ = Σ (1+λ)(m_t + m_{t−1}) / \|Θ\| | Not in code: `select1` uses KMM plus greedy non-adjacent nodes | **Eq. 7 is not the minimiser of Eq. 6.** Setting the gradient to zero gives θ = Σ (m_t + λ m_{t−1}) / ((1+λ)\|Θ\|). Use the correct minimiser and record the erratum. |
| P3 | Landmark count | \|U_t\| = 0.5 ("percentage of landmarks"), tuned in [0.48, 0.52] | `num` is passed in | Half the nodes as landmarks contradicts "select a few nodes" and makes O(\|U\|³) no better than O(n³). Follow 0.5 for E1 fidelity and note the contradiction. |
| P4 | Embedding size r and cluster read-out | Eq. 2: each row of C is on the simplex and its argmax is the cluster; §5 sets r = 1000 | The final `kmeans(Whole, 4, 'Replicates', 100)` is commented out (F7) | *Corrected 2026-10-11:* this is consistent. r is a fixed embedding width (Eq. 15 needs constant r so static rows of Φ can be kept), and k_t enters through landmark centres and the regulariser's eigenvector count. See D2. |
| P5 | Number of clusters ϱ_t | Elbow method (Fig. 7A) | Hard-coded 4 in the commented `kmeans` | The elbow is label-free but unstable to automate. An oracle k (the true count) uses ground truth. Decision needed (D3). |
| P6 | Dynamic-node score, Eq. 14 | Δε = ‖w_t − w̄_t‖² + ‖(w_t − θ_t) − (w̄_t − θ̄_t)‖², w̄ = (w_{t−1} + w_t + w_{t+1})/3; at t = 1 or t = τ, missing terms are ignored | `CA = (0.64·A2 + 0.36·(A1+A3))/3`; unsquared Euclidean distance; topology term only; ground-truth changed nodes injected (F3) | The paper confirms the lookahead (§4.4: "takes only G_{t−1}, G_t and G_{t+1} as input"). The code's weights differ from the paper and drop the second term. Use the paper's version. |
| P7 | Dynamic budget | μ = 0.16 of nodes | KK (a count) plus ground-truth additions (F9) | Use μ·n, rounded. |
| P8 | Landmark factorisation, Eqs. 8 and 15 | M⁰⁰ ≈ ΦΨ with Φ ≥ 0, Ψ ≥ 0, Φ1 = 1; static landmark blocks kept fixed (Φ_y = Φ_{y,t−1}, Ψ_y = Ψ_{y,t−1}) | In P-code / `select1` (BiGraph and A from KMM) | Use multiplicative NMF updates. The text swaps the x/y (static/dynamic) subscripts; read them as x = dynamic, y = static, matching "update Φ_x" in Algorithm 1. |
| P9 | Separated factorisation, Eqs. 10–11 | C^i = P^i Φ, H^i = Ψ Q^i; intra and inter terms | Hand-written loop over 50 blocks with multiplicative updates on H and B | Implement for general s with vectorised updates. The paper uses s = 50 for large graphs and s = 1 for small ones (§5.5). Eq. 11 indexes Q^i in both terms, likely a typo for Q^j; we use Q^j. |
| P10 | Bi-clustering regulariser, Eq. 13 | β·Tr(Fᵀ L_S F), L_S the **normalised** Laplacian of S = [[0, C], [Cᵀ, 0]], FᵀF = I; β = 20 | **Unnormalised** L = D − S built on H (not C); F = the first KK eigenvectors; distances added as `alpha*X` in the H update | Follow the paper (normalised Laplacian on C, weight β), using the KMM/CSBG alternating scheme [44]: F is the bottom eigenvectors, then a distance penalty in the factor update. |
| P11 | Temporal smoothing | Eq. 13 has α‖C_t − C_{t−1}‖²; Eq. 16 removes it once selective updating applies | Absent from `dyesP` | Consistent with Eq. 16; no smoothing term in the selective variant. |
| P12 | Repetitions | §5: five runs; README: ten runs | n/a | Minor inconsistency; report against the paper. |

### Findings that matter for evaluation (and for the thesis)
- **E1 (tuning on the test set):** §5 says Birth-Death-30K was the validation set for hyperparameter tuning, and Table 2 reports test results on Birth-30K. The published numbers therefore come from tuning on the evaluation dataset. Our protocol (report §5) separates the two.
- **E2 (real-data pseudo-labels):** Appendix C says the real-world "gold" labels come from running **DYNMOGA**, a competing method, on the graph aggregated over **all** timestamps. This confirms the proposal's pseudo-label concern, and these labels also use future information. Real-data NMI and NF1 are agreement with DYNMOGA's partition, not accuracy.
- **E3 (benchmark mismatch):** Appendix C describes Birth-Death with 40–60 communities and mixing parameter 0.2. The repo's `Dirth-Death/` files have 499 communities of 200–400 nodes, so they do not match. Treat them as "a Birth-Death instance", not the paper's exact data.
- **Hyperparameters (§5):** s = 50, r = 1000, |U| = 0.5, μ = 0.16, λ = 0.2, β = 20. The number of factorisation iterations (`ll` in the code) and α are not reported.

### Reimplementation spec (decisions confirmed by the user, 2026-10-11)
- **D1. PMI:** positive PMI, m_ij = max(log(w_ij · vol / (d_i d_j)), 0) on edges and 0 elsewhere (NetMF convention [47]).
- **D2. Embedding and read-out:**
  - Fixed width r = min(r_cfg, |U_t|) across the sequence; the paper uses r_cfg = 1000.
  - Labels are the argmax of each row of C, with C = Φ for landmarks and C = PΦ otherwise; rows lie on the simplex because P and Φ are row-normalised after each update.
  - k_t sets the number of landmark centres (Eq. 6) and the number of bottom eigenvectors F in the regulariser (Theorem 2).
- **D3. Choosing k_t:**
  - Main setting: an automated elbow, computing k-means inertia over the rows of M_t for k in [k_min, k_max] and picking the point of maximum distance from the chord on the normalised curve.
  - Diagnostic: **oracle k**, the reference community count at t, passed in by the runner as `k_schedule`. This is an explicit, labelled exception to the ground-truth separation and is never used for headline results.
- **D4. Landmarks:**
  - |U_t| = round(0.5·n), following §5.
  - Centres come from Eq. 6 using the **corrected** minimiser θ = Σ (m_t + λ_a m_{t−1}) / Σ (1 + λ_a), where λ_a = λ for nodes present at t−1 and 0 otherwise.
  - Each centre takes its nearest unassigned |U|/k nodes in turn.
- **D5. Optimisation:** multiplicative updates, since the paper gives only pseudocode, using Eq. 10's first-line form (C, H = ΨQ, Φ, Ψ).
  - Bi-clustering: in each subset, F holds the bottom k eigenvectors of the normalised Laplacian of [[0, C_i], [C_iᵀ, 0]]. With degrees frozen, the term becomes β·Σ C_al X_al, where X_al = ‖u_a/√d_a − v_l/√d_l‖², and it enters the P update's denominator as β·XΦᵀ.
  - F is refreshed every `f_every` iterations.
  - Iterations (`ll`) and α are not reported in the paper, so both are configurable.
- **D6. Initialisation (label-free replacement for the P-code `Initialize*`):**
  - Φ and Ψ start random; P starts from the row-normalised M_S0 plus noise; Q starts random.
  - The paper says embeddings start random (Fig. 8A).
- **D7. Selective update (Eqs. 14–16), original lookahead version:**
  - Δε follows Eq. 14 exactly: equal 1/3 weights; at t = 1 or t = τ the missing terms are dropped; θ is the nearest centre at each time. The paper subtracts centres in M-row space from rows in W-space, and this is implemented literally.
  - The top ⌈μn⌉ nodes are dynamic. New and reappearing nodes are always updated, count as mandatory work, and are reported separately.
  - Static nodes keep their C row. Landmark Φ rows and Ψ columns are fixed for static nodes that were landmarks at t−1.
  - Q (shared context) is re-estimated for all non-landmark nodes every step. This is shared work, not a membership update, and is reported as such.
- **D8. Lookahead adapter:**
  - The output for t is produced once t+1 arrives, and rows record `available_at`.
  - The final snapshot is processed without t+1, as the paper specifies.
  - Lookahead runs do not support checkpoint resume yet (E1 runs are small).
- **D9. Subsets:** s is configurable. With Eq. 11 included, the split objective equals the unsplit one in (P, Q), so s affects only the scheduling and the per-subset regulariser. Small graphs use s = 1, as in §5.5.

### 2026-10-11: read-out revised after a measured failure (supersedes D2's argmax)
- **Measurement** (planted graph, 5 communities × 40 nodes, oracle k = 5, scratch script): argmax of C gives NMI 1.00 at r = 5, 0.85 at r = 10 (10 clusters), 0.69 at r = 25 (24 clusters) and 0.55 at r = 100 (62 clusters). K-means with k on the same C gives 1.00 for r ≤ 25. With the paper's r = 1000 on a small graph, r = min(r, |U|) = |U|, so the landmark factorisation has full rank, each landmark gets its own column, and argmax fragments the clusters.
- **Decision (user, 2026-10-11):**
  - r is fixed at k_max (default 20), an upper bound on k_t, so static embeddings can be kept (Eq. 15).
  - Labels come from k-means with k_t on the rows of C (n_init = 10), matching the code's commented-out `kmeans(Whole, k, 'Replicates', 100)`.
  - Deviations from the paper: r ≠ 1000, and k-means replaces Eq. 2's argmax.
  - The k-means read-out runs over all nodes every snapshot. This is shared work that is timed (`time_readout`) but not counted as node updates; a static node's label can change even though its embedding is frozen.
- **Finding, β scale:** with our formulation, the penalty entries X average about 0.04, so β·X ≈ 0.8 at β = 20, against P-update denominators in the hundreds. Labels were identical at β = 20 and β = 0. The paper's β is not transferable across graph sizes or formulations, so the bi-clustering contribution must be checked by ablation (w/o BR), not assumed.

### 2026-10-11: PMI window revised after a measured failure (supersedes D1)
- **Measurement** (Birth-Death subsample, 6 communities, about 1,200 nodes, oracle k = 6, r = 20, first snapshot, graph seeds 1–3):

  | PMI | NMI at t0 | Empty landmark rows (of 600) | Density of M |
  |---|---|---|---|
  | T = 1 (the paper's printed formula) | 0.511 / 0.420 / 0.524 | 256 / 225 / 217 | 3.2% |
  | T = 2 | 1.000 / 1.000 / 1.000 | 0 / 0 / 0 | 16.6% |

  With T = 1, M is non-zero only on edges. The landmark block M⁰⁰ keeps only landmark–landmark edges, so many landmark rows are empty and Φ carries no structure (k-means on Φ: NMI 0.07). The paper's landmark scheme needs multi-hop co-occurrence.
- **Decision (user, 2026-10-11):** positive NetMF PMI with window T = 2 (`pmi_window`), max(log(vol/T · Σ_{r≤T} (D⁻¹A)^r D⁻¹), 0). This matches the code's `PMI(A2, 2)` and the paper's reference [47]. Deviation: the paper's printed formula is the T = 1 case, which fails with its own landmark scheme.
- **Diagnostic note:** with T = 2, rescaling Φ's rows after an unconstrained multiplicative step remains a heuristic. In isolation, a constrained (sum-to-one) multiplicative update did not beat it (scratch test, k-means on Φ: 0.83 vs 0.86), so it is kept.

## 2026-10-11: E1 pilot results (Birth-Death subsample)

**Setup:** configs `configs/e1_birthdeath_*.yaml`, graph and algorithm seeds 1–3 (each seed draws a different 6-community subsample of about 1,200 nodes), 10 snapshots. The summary is in `reports/e1_pilot_birthdeath.csv`; raw runs are in `results/` (not committed).

| Implementation | Mean NMI | Mean NF1 | Nodes updated (t ≥ 1) | Total time |
|---|---|---|---|---|
| Published (paper Table 2, Birth-30K) | 99.9 | 90.2 | 16% (nominal) | not comparable |
| MATLAB local run | — | — | — | not possible (P-code, F1–F7) |
| Python DyG-MF, oracle k | 0.999 ± 0.001 | 1.000 ± 0.000 | 32.1% ± 0.4 | 10.1 s ± 0.7 |
| Python DyG-MF, elbow k | 0.988 ± 0.017 | 0.992 ± 0.014 | 31.6% ± 1.1 | 19.6 s ± 0.8 |
| Python DyG-MF, μ = 1 (like "w/o SEU") | 0.999 ± 0.001 | 1.000 ± 0.001 | 100% | 15.7 s ± 0.6 |
| Per-snapshot Louvain | 1.000 | 1.000 | 100% | 0.8 s |

**Interpretation and limits:**
- **Ceiling effect.** The subsample drops every edge to the 493 communities that were not drawn, so it is far easier than the full benchmark. Louvain is perfect, so this pilot shows the reimplementation *works*, but it cannot tell DyG-MF apart from simple baselines. A harder E1 setting is needed: more communities, inter-community edges kept, or the planted generator with mixing.
- **Realised budget ≈ 2× nominal μ.** Landmarks are re-selected every snapshot, and newly chosen or dynamic landmarks are re-estimated, so about 32% of nodes are recomputed at μ = 0.16. The budget accounting in E4/E5 must use realised counts.
- **Selective updating saved time:** 10.1 s against 15.7 s for full updating, at equal NMI here.
- **Contrast with the planted pilot (scratch, 2026-10-11).** On a small planted sequence with a merge and a birth, μ = 0.16 drifted (NMI from 1.00 to 0.60 over 6 snapshots), while μ = 1 tracked from-scratch runs. The Birth-Death subsample draws contain no events. This is preliminary evidence that frozen embeddings drift under structural events, which bears directly on RQ3 and E6. It is a 3-seed pilot, not a result.
- **Checkpoint verdict (25 Oct gate, preliminary):** the reimplementation is label-free, fully specified (D1–D9 plus two measured revisions) and recovers easy structure. It is acceptable to build on, provided E1 is repeated on a harder setting before the final tables.

## 2026-10-12: Week 3, causal estimators

### Implementation
- `methods/scores.py` holds pure causal scores over rows aligned to the current node index:
  - `one_step`: ‖w_t − w_{t−1}‖²
  - `ewma_score` / `ewma_update`: the history is updated only after step t's output exists
  - `community_profile`: Jensen–Shannon divergence (base 2) between the node's neighbour distribution over the t−1 communities at t−1 and at t, with explicit "unknown neighbour" and "no neighbours" buckets
  - `combined`: the mean of rank-normalised one-step, EWMA and profile scores
  - `random`
- `DyGMFConfig.scorer` selects the score. `CausalDyGMF` never receives t+1. With `scorer = eq14` it is the paper's score with the t+1 terms dropped, as the paper itself does at t = τ.
- Selection diagnostic: `StepResult.selected` holds the score-chosen nodes, excluding mandatory ones. Per snapshot, precision, recall and F1 are computed against the nodes whose reference community changed between t−1 and t. This is a diagnostic only (report §5).
- `KindScores.mean_operational_delay` measures delay from when an output became available (`available_at`), so the lookahead version pays for waiting for t+1.
- Cancellation test (`tests/test_scores.py`): our original proposal's community-relative formula equals the one-step score exactly, and the corrected profile score differs on a hand-built example.
- The runner accepts `--method`, `--param KEY=VALUE`, `--name` and `--clear-params` overrides, all recorded in the manifest. `scripts/run_e2_e3.sh` and `scripts/summarise_runs.py` rebuild the pilot tables from saved outputs.

### Data and protocol
- Data: `configs/e2e3_{gradual,abrupt}.yaml`, 10 planted communities × 40 nodes, 10 snapshots, p_in 0.25 and p_out 0.0068, so about 20% of each node's edges cross communities (the Green benchmarks' mixing parameter).
  - Gradual: 5% of nodes move per step.
  - Abrupt: merge at t3, split at t5, birth at t6, death at t8.
- DyG-MF: oracle k (to isolate selection effects), r = 20, μ = 0.16.
- Splits: validation seeds 101–103 for all choices; test seeds 1–3 for the reported pilot.
- EWMA γ tuning (validation, mean NMI over both regimes): γ = 0.2 → 0.956, 0.5 → 0.950, 0.8 → 0.952. γ = 0.2 was chosen; the differences are within one standard deviation, so the choice is weak.

### E2/E3 pilot (test seeds 1–3; `reports/e2e3_pilot.csv`)
| Method | Gradual NMI | Abrupt NMI | Abrupt event F1 | Operational delay | Selection recall (gradual / abrupt) | Updated |
|---|---|---|---|---|---|---|
| Original (lookahead Eq. 14) | 0.886 ± 0.008 | 0.977 ± 0.009 | 0.67 | 1.25 | 0.19 / 0.21 | 36% |
| Causal Eq. 14 (no t+1) | 0.912 ± 0.014 | 0.971 ± 0.010 | 0.49 | 0.44 | 0.42 / 0.03 | 35% |
| Causal one-step | 0.915 ± 0.015 | 0.968 ± 0.016 | 0.72 | 0.17 | 0.52 / 0.45 | 35% |
| Causal EWMA (γ = 0.2) | 0.928 ± 0.004 | 0.976 ± 0.012 | 0.60 | 0.11 | 0.54 / 0.44 | 35% |
| Causal community profile | 0.991 ± 0.007 | 0.961 ± 0.018 | 0.67 | 0.08 | 1.00 / 0.53 | 36% |
| Causal combined | 0.964 ± 0.010 | 0.979 ± 0.000 | 0.82 | 0.08 | 0.79 / 0.46 | 35% |
| Random selection | 0.879 ± 0.008 | 0.951 ± 0.016 | 0.50 | 0.00 | 0.17 / 0.18 | 35% |
| DyG-MF μ = 1 (all updated) | 0.995 ± 0.003 | 0.985 ± 0.009 | 0.69 | 0.08 | 1.00 / 1.00 | 100% |
| Louvain per snapshot | 1.000 ± 0.000 | 0.995 ± 0.005 | 0.90 | 0.08 | — | 100% |

### Preliminary findings (3 seeds; not yet results)
1. **RQ1:** removing the lookahead did not reduce quality. Causal scores match or beat the original in both regimes, and operational delay drops from 1.25 to about 0.1 snapshots, because the lookahead output for t is only available at t+1.
2. **The paper's Eq. 14 is a weak selector.** Its changed-node recall is close to random's in the gradual regime (0.19 vs 0.17); without t+1 it is near zero in the abrupt regime (0.03), selecting mostly nodes whose community did not change.
3. **RQ2:**
   - The corrected community-profile score dominates under gradual membership change: recall 1.00, and NMI 0.991 against 0.995 for updating everything, at about a third of the updates.
   - It is weaker under abrupt events (0.961). Merges and splits change many nodes' neighbourhoods together, so the t−1 communities stop being a good reference.
   - The combined score is the most even across regimes and best on event F1.
4. **A framing risk for the thesis:** per-snapshot Louvain beats every DyG-MF variant on these planted graphs (0.995–1.000), in a fraction of the time. Planted partitions with clear modular structure favour modularity optimisation. Claims must be about *selection within an incremental factorisation method* (with μ = 1 as the reference), not that DyG-MF beats static baselines. The real-data runs (E8) will test whether the planted-graph advantage persists.
5. **The realised update fraction is about 35% at μ = 0.16** for every scorer, because landmark re-selection frees extra rows. This confirms the Week 2 accounting finding.

### Estimator selection (validation seeds 101–103; `reports/e3_validation_selection.csv`)
| Scorer | Abrupt NMI | Gradual NMI | Mean |
|---|---|---|---|
| community profile | 0.960 | 0.995 | **0.978** |
| combined | 0.973 | 0.955 | 0.964 |
| EWMA (γ = 0.2) | 0.971 | 0.941 | 0.956 |
| one-step | 0.971 | 0.915 | 0.943 |
| Eq. 14 (no t+1) | 0.969 | 0.915 | 0.942 |

- **Decision:** the community-profile score is frozen as the estimator for the allocation experiments (E4, E5), using the selection rule fixed beforehand (mean validation NMI across both regimes). The ranking matches the test pilot, so the choice is not seed-specific.
- **Known weakness, carried forward:** profile is the weakest scorer under abrupt events. The combined score stays the fallback if E4's abrupt regimes show this matters.
- **Timing caveat:** the validation and test grids ran while the machine was heavily loaded (load average about 10; the validation grid got 29% CPU and took 21 min). Wall-clock times from these pilots are unreliable and must not be used for efficiency claims. E5 timings will be measured on a quiet machine with thread settings pinned.

## 2026-10-13: Week 4, adaptive budgets (E4) and first E5 curves

### Implementation
- `methods/budget.py`, selected by `DyGMFConfig.budget`. Every rule takes the scores of the selectable (non-mandatory) nodes and the number of active nodes.
  - `fixed`: ceil(μ · n_active), the published setting, with no caps. This is the same count as Weeks 2–3, so earlier results are unchanged.
  - `median_mad`: nodes with score > median + k · MAD (strict `>`; k = 2). This is the original proposal's rule.
  - `past_calibrated`: nodes whose score exceeds the q-quantile of the scores pooled over the previous `window` snapshots (q = 0.84, window = 3). With no history yet, it requests the fixed budget. Scores join the history only after the budget for t exists.
  - Both adaptive rules are clipped to [ceil(0.02 n), floor(0.6 n)].
  - All settings were declared in the configs before any E4 run. None was tuned on the test seeds.
- `StepResult` gains `raw_candidates`, `requested_budget`, `actual_budget` and `cap_exception`, and `per_snapshot.csv` records them.
  - In Week 4, mandatory (new or reappearing) nodes are updated on top of the budget.
  - `cap_exception` flags steps where the mandatory nodes alone exceed the maximum cap. Week 5 deducts mandatory work from a cost allowance.
- The budget history is part of the checkpoint state. Both adaptive rules were added to the online contract tests (no future access, no label leakage, exact resume, determinism).
- Threshold tests (`tests/test_budget.py`):
  - **Uniform scores under median/MAD:** gives raw = 0, while the minimum cap still requests 2 nodes.
  - **Low-change history followed by a uniform jump:** past calibration selects every node (capped at 60%), while median/MAD selects none.
  - **Sustained high change:** after the window fills, past calibration falls back to about (1 − q) · n. This is recorded as the rule's known behaviour, not asserted away.
- Generator: `edge_persistence` p keeps the t−1 state of a node pair whose same-community status did not change, with probability p. Pairs whose membership changed are always redrawn.
- Runner: each step now records the **realised** change.
  - `edge_churn`: |E_t △ E_{t−1}| / |E_t ∪ E_{t−1}|
  - `true_change`: the share of nodes in V_t ∪ V_{t−1} that arrived, departed or changed reference community

### Data and protocol
- Configs `configs/e4_{stable,noise,gradual,abrupt}.yaml`: the same planted graphs as E2/E3 (10 × 40 nodes, p_in 0.25, p_out 0.0068), but over 12 snapshots, with the community-profile score frozen from Week 3 and oracle k.
- Run with `scripts/run_e4_e5.sh`; `scripts/e4_e5_report.py` builds the tables and figures. Test seeds 1–3, 96 runs.

| Regime | Setup | Realised edge churn | Realised true change |
|---|---|---|---|
| stable | no moves, p = 0.9 | 0.15 | 0 |
| noise | no moves, p = 0 (every pair redrawn) | 0.89 | 0 |
| gradual | 5% moved per step, p = 0.9 | 0.27 | 0.05 each step |
| abrupt | merge t4, split t6, birth t8, death t10, p = 0.9 | 0.15 quiet, 0.17–0.27 at events | 0.20 / 0.10 / 0.09 / 0.05 at events, 0 between |

### E4 pilot (test seeds 1–3; `reports/e4_regimes.csv`, `reports/figures/e4_timeline.png`)
"Selected" is the mean actual budget as a share of active nodes (t ≥ 1). "Updated" adds mandatory and freed landmark rows.

| Regime | Policy | Mean NMI | Selected | Updated | Selected at change / quiet steps |
|---|---|---|---|---|---|
| stable | fixed 16% | 0.992 ± 0.009 | 16% | 23% | — / 16% |
| stable | median/MAD | 0.997 ± 0.002 | 42% | 47% | — / 42% |
| stable | past-calibrated | 0.998 ± 0.001 | 16% | 23% | — / 16% |
| noise | fixed 16% | 0.998 ± 0.001 | 16% | 36% | — / 16% |
| noise | median/MAD | 0.998 ± 0.002 | 11% | 32% | — / 11% |
| noise | past-calibrated | 0.998 ± 0.002 | 16% | 35% | — / 16% |
| gradual | fixed 16% | 0.974 ± 0.020 | 16% | 27% | 16% / — |
| gradual | median/MAD | 0.987 ± 0.011 | 11% | 22% | 11% / — |
| gradual | past-calibrated | 0.973 ± 0.010 | 16% | 27% | 16% / — |
| abrupt | fixed 16% | 0.959 ± 0.006 | 16% | 25% | 16% / 16% |
| abrupt | median/MAD | 0.968 ± 0.007 | 42% | 48% | 42% / 42% |
| abrupt | past-calibrated | 0.966 ± 0.005 | 16% | 24% | 20% / 13% |
| abrupt | full update (μ = 1) | 0.986 ± 0.005 | 99% | 100% | — |

Past calibration in the abrupt regime, mean selected share by event: merge 33%, split 10%, birth 26%, death 13% (quiet steps 7–19%). No cap exceptions occurred: the largest arrival, a birth of 40 nodes among 440, is 9%.

### First E5 curves (`reports/e5_curves.csv`, `reports/figures/e5_curves.png`)
Fixed μ ∈ {5, 10, 16, 25, 50, 100}%, with mean NMI against cumulative node updates over t ≥ 1.
- Stable and noise: every μ gives 0.990–0.999, so even 5% (650 updates against 4,400 for full updating) loses nothing measurable.
- Gradual and abrupt: NMI is not monotone in μ below 50% (abrupt: 5% gives 0.947, 10% 0.964, 16% 0.959, 25% 0.952, 50% 0.971, 100% 0.986). Three-seed noise from k-means and landmark sampling is as large as the budget effect, so only full updating clearly separates.

### Preliminary findings (3 seeds; not yet results)
1. **Median/MAD is degenerate on community-profile scores.**
   - When most nodes' neighbour profiles are unchanged (stable and abrupt, p = 0.9), most scores are exactly 0. The median and MAD are then 0, and every node with any edge change is a candidate.
   - It selects 42% in stable phases, 2.6× the fixed budget, with no gain. Its budget is flat across abrupt events (42% at change steps, 42% at quiet ones), so it does not respond to change.
   - It only behaves like a threshold under noise or gradual change, where scores are continuous. There it selects 11% and does slightly better than fixed in the gradual regime (0.987 vs 0.974, within the seed spread).
2. **Past calibration responds to change but does not save work.**
   - It moves budget to change steps (20% vs 13% at quiet steps; merge 33%, birth 26%). At the same total work as fixed 16%, it gives a small NMI gain under abrupt events (0.966 vs 0.959).
   - Being relative to its own history, it settles at about 1 − q = 16% in any steady state, including stable and noise. So it never drops to near zero when nothing changes, and under sustained change (gradual) it is identical to fixed.
3. **Splits are invisible to the community-profile score.** A split node's neighbours were all in one community at t−1, so its profile barely moves. Past calibration selects *less* than fixed at the split (10%).
   - After the split, every selective policy plateaus at 0.92–0.95 NMI, while full updating recovers to 0.99.
   - This is the same frozen-embedding drift seen in the Week 2 planted pilot. It is direct motivation for the refresh policy (RQ3, E6) rather than something a budget rule can fix.
4. **Fixed 16% overspends when nothing changes.** In the stable and noise regimes, 5% matches full updating. What adaptivity could save here comes from *lowering* the budget in quiet phases, which neither rule does.
5. **Cost accounting:** realised updates exceed the selected share by 7–20 points (mandatory nodes and freed landmark rows, as in Weeks 2–3), and most of all under noise, where landmarks are reselected. E5's cost model must use realised counts.

### Carried forward
- **Rule to compare in Week 5:** past calibration with an absolute floor, meaning a score must also exceed a noise level estimated on stable validation sequences. It could keep the change response and also drop the budget in quiet phases. It is not built here (week-by-week rule).
- **Decision for the user:** which adaptive rule E5 builds on. The evidence above favours past calibration over median/MAD.
- **The E5 curves need more seeds** (or longer sequences) before the non-monotone region can be read.

## 2026-10-13: Week 4b, review response and pre-registered protocol

Astra reviewed the Week 4 briefing (relayed by the user). The review was adopted with the reservations noted under "Not adopted" below. This entry was written **before** any Week 4b run.

### Checks and fixes adopted
- **Random streams (fixed).**
  - Before this change, the factorisation drew `rng.random((len(dyn), n_u))` and `rng.permutation(len(dyn))` from one shared generator. A policy that updated a different number of nodes therefore shifted every later random choice (landmark centres, k-means read-out, initialisations).
  - Each random phase of each snapshot now has its own stream, keyed by (seed, t, phase) (`RNG_PHASES` in `methods/dygmf.py`). A test checks that two budgets give identical landmarks at every snapshot.
  - The generated data is unchanged (dataset hashes verified against saved manifests). Method outputs change slightly, so the Week 2–4 numbers are reproducible only at their recorded commits, and the E4 grid is rerun below.
- **Recompute breakdown.** Per step, the diagnostics record `n_mandatory`, `n_selected` and `n_landmark_only` (free landmark rows that were neither mandatory nor selected). These three are disjoint and sum to `n_updated` (tested).
- **Coordinate check.** Static rows keep their old embedding, while free landmark rows are re-initialised and re-estimated, so the latent axes could permute between steps. Per step, the diagnostics record:
  - `anchor_fraction`: the share of landmark rows kept fixed;
  - `coord_cosine`: the mean cosine between old and new factor rows of re-estimated landmarks that existed before;
  - `coord_cosine_matched`: the same after the best column permutation.

  A large matched-minus-raw gap would mean the axes were permuted.
- **Score shape.** Per step, the diagnostics record `score_zero_frac`, `score_pos_median` and `score_pos_q90` over the selectable nodes.
- **New budget rules.**
  - `absolute` (score > τ)
  - `past_absolute` (score > max(Q_q(history), τ))
  - `replay` (a fixed count per step, for the offline timing control)
- **Mixed-demand sequences.** `configs/e4b_mixed.yaml`: 50 snapshots, fixed population and community count, so oracle k is constant and carries no event information. Random bursts (start probability 0.1, 1–6 steps, 6% of nodes moved per step) alternate with quiet steps, and the burst timing is drawn from the graph seed.

### Protocol (fixed before running)
- **τ calibration:**
  - Run fixed 16% on the mixed config with bursts disabled (no membership change), validation seeds 101–110.
  - Pool the selectable nodes' scores over t ≥ 1 and set τ_α = Q_{1−α} for α ∈ {0.01, 0.05, 0.10}.
- **Validation grid** (mixed config, seeds 101–110):
  - fixed μ ∈ {5, 10, 16}%
  - `past_calibrated` with q ∈ {0.84, 0.90, 0.95}
  - `absolute` with α ∈ {0.01, 0.05, 0.10}
  - `past_absolute` with every (q, α) pair
- **Selection rule:** for each adaptive family, pick the setting with the highest mean validation NMI among those whose mean recomputed node updates (`n_updated`, t ≥ 1) do not exceed fixed 10%'s. If no setting qualifies, pick the one with the fewest updates.
- **Test** (mixed config, fresh seeds 201–220, paired by seed): fixed 5/10/16%, full update, the three selected adaptive settings, and a random-timing control. The control replays the best adaptive setting's per-step selected counts in a seeded random permutation; it is labelled offline because it uses the finished run.
- **Primary comparison:** each adaptive setting against fixed 10%. Report the paired difference in mean NMI per sequence, with a 95% t-interval from the standard deviation of the paired differences, together with the ratio of recomputed updates. Secondary comparisons are against fixed 5% and 16%, plus NMI within burst windows (burst steps and the 2 steps after).
- **Pre-declared tolerance:** 0.005 NMI. An adaptive rule "saves work" if it uses fewer updates than a fixed policy and its CI lower bound against that policy is above −0.005. It "improves quality" if it uses no more updates and its CI lies above 0. Otherwise the result is "inconclusive" or "no benefit", as the interval shows.
- **Robustness:** fixed 10% and the best adaptive setting rerun on the test seeds with elbow k (no oracle).
- **Seeds 1–3** from Week 4 are now exploratory only.

### Split diagnostic (feeds Week 6)
- Isolated merge, isolated split and a quiet control, validation seeds 101–105.
- Budgets 16%, 50% and 100%, plus an offline run that also forces the planted split community's nodes to update.
- Recorded alongside: the internal-density drop of each t−1 predicted community, computed by the evaluator.

### Not adopted, or deferred
- **Mixture models and CUSUM:** deferred, as the review advised.
- **Median/MAD:** not carried into the new grid. Its failure is mechanical (a zero threshold when most scores are 0), so more seeds would not change it.
- **Random edge loss without membership change:** the generator has no such event. The noise-only regime of the rerun E4 grid serves as the structural false-alarm control instead.

## 2026-10-13: Week 4b results

All runs below use the per-phase random streams. Tables: `reports/e4b_*.csv`, `reports/split_diagnostic.csv`, and the rerun `reports/e4_regimes.csv` and `reports/e5_curves.csv`.

### τ calibration (validation seeds 101–110, 196,000 quiet scores; `reports/e4b_tau_calibration.csv`)
τ_0.01 = 0.109, τ_0.05 = 0.070 and τ_0.10 = 0.053. 27% of the quiet scores are exactly 0.

### Selection (validation; `reports/e4b_validation.csv`, `reports/e4b_selection.json`)
- **Limit:** fixed 10% used 3,828 recomputed nodes.
- **Chosen:** past `q0.95` (0.965), absolute `α0.01` (0.974), and past+absolute `q0.84, α0.05` (0.978, the best of the three).
- **Note:** `pastabs_q0.84_a0.01` is identical to `abs_a0.01`, because τ_0.01 exceeds the 84th percentile of the history at every step.

### Test (seeds 201–220, paired; `reports/e4b_test.csv`, `reports/e4b_paired.csv`)
| Policy | Mean NMI | NMI in burst windows | Recomputed nodes | of which selected | of which landmark-only | Selected per step at change / quiet |
|---|---|---|---|---|---|---|
| fixed 5% | 0.956 ± 0.014 | 0.937 | 2,936 | 980 | 1,956 | 20 / 20 |
| **absolute α0.01** | **0.982 ± 0.007** | **0.982** | 2,965 | 1,021 | 1,944 | 46 / 8 |
| past q0.95 | 0.974 ± 0.011 | 0.968 | 3,217 | 1,306 | 1,911 | 45 / 18 |
| past+absolute q0.84 α0.05 | 0.983 ± 0.007 | 0.984 | 3,781 | 1,967 | 1,814 | 82 / 19 |
| random-timing control (offline) | 0.966 ± 0.008 | 0.950 | 3,793 | 1,967 | 1,826 | 40 / 40 |
| fixed 10% | 0.985 ± 0.006 | 0.984 | 3,794 | 1,960 | 1,834 | 40 / 40 |
| fixed 16% | 0.986 ± 0.005 | 0.985 | 4,817 | 3,136 | 1,681 | 64 / 64 |
| full update | 0.993 ± 0.002 | 0.993 | 19,600 | 19,600 | 0 | 400 / 400 |

Paired differences in mean NMI per sequence, with 95% CIs (n = 20):
| Comparison | Δ NMI [95% CI] | Work ratio | Pre-declared verdict |
|---|---|---|---|
| absolute vs fixed 5% | **+0.027 [+0.022, +0.031]** (bursts +0.045) | 1.01 | "inconclusive": it used 1% more work, so the "no more updates" condition failed narrowly |
| absolute vs fixed 10% | −0.002 [−0.004, −0.001] | **0.78** | **saves work** (within the 0.005 tolerance) |
| past+absolute vs fixed 10% | −0.001 [−0.003, +0.000] | 0.997 | saves work by the pre-declared rule, but the saving is only 0.3%, which is practically negligible (corrected 2026-10-13 after review: first reported here as "inconclusive") |
| past+absolute vs fixed 16% | −0.003 [−0.004, −0.001] | 0.78 | saves work |
| past q0.95 vs fixed 10% | −0.011 [−0.014, −0.007] | 0.85 | worse |
| past+absolute vs its random-timing replay | **+0.017 [+0.014, +0.020]** | 1.00 | timing effect |

- **Elbow k (no oracle; `reports/e4b_elbow.csv`):** past+absolute vs fixed 10% gives −0.002 [−0.003, −0.000] at a work ratio of 1.00. This matches the oracle-k result, so the conclusions do not depend on oracle k.
- **Power:** sd of the paired differences is 0.003–0.011, so 20 pairs resolve about 0.002–0.005. That is enough for the comparisons above.

### Diagnostics (`reports/e4b_diagnostics.csv`)
- **Coordinates.** For the selective policies, 71–78% of landmark rows are kept fixed. The raw row cosine is 0.89–0.93 and the matched cosine 0.94–0.95, so the axes stay almost aligned and frozen rows remain comparable.
  - Under full update (no anchors) the raw cosine drops to 0.09 while the matched cosine is 0.79, so the axes do permute. That is harmless there, since every row is recomputed.
  - The concern is therefore real in principle but small for selective policies. The largest gap is 0.067, at fixed 5%.
- **Accounting.** Landmark-only recomputation is 1,700–1,950 nodes per sequence for every selective policy: **50–66% of all recomputed work, regardless of the budget.** The budget controls less than half of the actual work. Week 5's cost model must treat landmark re-selection as a separate, budget-independent cost (and possibly a lever of its own).

### Rerun E4 regimes (seeds 1–3) with the absolute rule (τ_0.01)
- The Week 4 conclusions hold under the new streams: median/MAD selects 42% when quiet, and past calibration settles at about 16% (abrupt 0.963 vs fixed 0.958). Individual values moved by up to 0.01 (gradual fixed 0.974 → 0.984), which shows how noisy 3 seeds are.
- **τ does not transfer across noise levels**, as the review warned.
  - **noise-only (p = 0):** absolute selects 60% (the maximum cap), because every score exceeds a τ calibrated at p = 0.9.
  - **stable:** 2% (minimum cap), NMI 0.979 vs 0.988 for fixed 16% at half the work.
  - **gradual:** 9% (0.983 vs 0.984 at 22% less work).
  - **abrupt:** 7% at change vs 2% when quiet (0.955 vs 0.958 at 41% less work).

### Split diagnostic (validation seeds 101–105; `reports/split_diagnostic.csv`)
| Event at t4 | fixed 16% | 50% | 100% | 16% + planted nodes forced (offline) | Density drop at event / quiet max |
|---|---|---|---|---|---|
| split | 0.978 | 0.981 | 0.985 | 0.980 | **0.48** / 0.09 |
| merge | 0.952 | 0.968 | 0.978 | 0.948 | 0.05 / 0.06 |
| quiet | 0.997 | 0.996 | 0.998 | — | — / 0.06 |

(Mean NMI over t ≥ 4.)

### Findings (supersede the Week 4 preliminary findings where they differ)
1. **Adaptive timing pays off when the budget is tight.**
   - At about 5% selected, the absolute rule beats fixed 5% by +0.027 NMI (+0.045 in burst windows) at the same work.
   - It matches fixed 10% within 0.002 using 22% less work.
   - Replaying the same counts at random times loses 0.017. So *when* updates happen matters, and the score-driven rule times them well.
2. **When the budget is not tight, an even spread is as good.** At about 10% selected, past+absolute matches fixed 10% within tolerance, saving only 0.3% of the work (with oracle and elbow k alike). Fixed spreading already gives bursts enough updates. The gain from adaptivity is concentrated at the low-budget end of the quality–work curve.
3. **The gain comes from the absolute threshold.** Past calibration alone is worse than fixed 10% at 15% less work. The rolling quantile adds little on top of τ (validation `pastabs_q0.84_a0.01` = `abs_a0.01`).
4. **τ is noise-level specific.** Calibrated at 90% edge persistence, it hits the 60% cap when every edge is redrawn. A deployable rule needs τ tied to the current noise level. Candidates for Week 5: estimate τ online from a robust statistic of the score distribution, or calibrate per dataset on an initial warm-up window, stated as an assumption.
5. **The budget controls less than half of the work.** Landmark re-selection accounts for 50–66% of recomputation whatever the budget. Real savings need Week 5 to price landmark work, and possibly to stabilise landmarks.
6. **Merges, not splits, cause the post-event plateau.** In isolation, a split costs little (0.978 vs 0.985 full), while a merge costs more (0.952 vs 0.978). Forcing the merged nodes to update does not help (0.948), but larger budgets do. So the merge damage is not a selection miss: it is wider drift in the frozen embedding, which is a refresh question (Week 6).
   - Week 4's "splits are invisible" attribution is therefore withdrawn: in the abrupt sequence the split followed a merge.
   - The internal-density drop flags splits cleanly (0.48 vs ≤ 0.09) but not merges (0.05). A Week 6 trigger needs a merge signal as well, for example a rise in inter-community edge density between two t−1 communities.
7. **The coordinate concern was checked.** Re-estimated landmark axes stay aligned with the old ones (matched minus raw cosine of 0.02–0.07) for the selective policies.

### Thesis framing (updated)
- Selecting *which* nodes to update gives the large gain (Week 3).
- Choosing *how many* adds a measurable gain at tight budgets, through timing: +0.027 NMI over fixed 5% at equal work, or the same quality as fixed 10% with 22% fewer updates. Above that, it adds nothing over a well-chosen fixed budget.
- Both statements hold within these planted, fixed-population sequences with a calibrated noise level. The τ-transfer failure is a stated limitation.

## 2026-10-13: Week 4b, second review and confirmation protocol

Astra reviewed the Week 4b follow-up (relayed by the user). Adopted corrections to wording and interpretation:
- **Absolute vs fixed 5%:** it improves NMI by 0.027 with about 1% *more* recomputation. It is not "at the same work". The pre-declared verdict stays "inconclusive".
- **Timing:** the random-timing replay established a timing effect for past+absolute only. The absolute rule's own replay is run below.
- **Landmark overhead:** landmark-only updates dominate the recomputed-node *count*. Whether they dominate *runtime* is for Week 5 profiling to show.
- **Merge damage:** "it spreads beyond the involved nodes" is not established. The diagnostic compared one forced update of the involved nodes against larger budgets held over several snapshots, so spatial extent and repair duration are confounded. Week 6 separates them (involved communities once, involved communities repeatedly, a temporary global increase, a full refresh).
- **Coordinates:** the check excludes column permutation, not scaling or other changes in embedding geometry.
- **Verdict error:** past+absolute vs fixed 10% meets the pre-declared "saves work" rule (work ratio 0.9967). I had misreported it as inconclusive; corrected above, noting that the saving is negligible.

### Confirmation protocol (fixed before running)
Purpose: confirm the winning policy (absolute) without oracle k, and test its timing mechanism directly.
- **Causal k throughout:** `k_mode: elbow`.
- **τ recalibrated under elbow k:** the same procedure as before (quiet validation sequences, seeds 101–110), with α = 0.01 fixed from the first selection.
- **Validation (seeds 101–110, elbow k):** fixed μ ∈ {4, 5, 6, 7, 10}% and absolute (α = 0.01).
- **Primary comparator, fixed now:** the smallest fixed μ in {4, 5, 6, 7}% whose mean validation work is at least the absolute rule's mean validation work.
- **Primary comparison:** absolute vs that comparator. Paired difference in mean NMI per sequence, 95% t-interval, n = 20. The verdict is "improves quality" if the CI lower bound is above 0 and the mean work ratio is ≤ 1. No new work tolerance is introduced. If the realised test work ratio exceeds 1, that is reported as is.
- **Secondary comparisons:**
  - absolute vs fixed 10% ("saves work" rule with the 0.005 tolerance);
  - absolute vs its own random-timing replay: 5 seeded permutations per sequence, averaged within each sequence before the paired analysis.
- **Fresh test seeds 301–320.** Seeds 201–220 remain the Week 4b test set and are not reused for these designed-after-results checks.

### Week 5 plan (adopted from the review; not started)
1. Profile real execution time by phase: PMI, landmark selection, landmark factorisation, other factorisation, scoring/allocation, read-out. Fit uniform and degree/sparsity cost models from saved states, checked on held-out sizes.
2. Cost-feasible allocation (score-only, score-per-cost, random feasible) under the current landmark policy. Shared and mandatory work H_t is deducted first, in the same cost units, without double counting.
3. Only if profiling shows landmark work is a large share of runtime: a limited-turnover landmark policy (keep surviving landmarks, replace departed ones, cap extra replacements per step at a validation-chosen fraction), as a separate 2 × 2 ablation with the allocation policy.
4. Per-sequence warm-up calibration of τ (5 or 10 snapshots, chosen on validation). Evaluate it on a membership-change × noise-level grid (including a low-to-high noise transition and change starting during warm-up), on fresh seeds.

**Deferred to Week 6:**
- merge trigger (rise in inter-community edge density between t−1 predicted communities, calibrated on the per-snapshot maximum over pairs);
- repair-policy comparison;
- random edge-loss control for the density-drop detector;
- periodic-refresh baseline.

**Later or optional:** continuous noise tracking; a degree/persistence null model for the score.

## 2026-10-15: Evidence freeze and corrections

- **Code freeze.** Commit `743a44a` holds the code that produced every Week 4 and 4b report. Their manifests record the Week 3 commit with `code_dirty: true`; rerunning three saved runs at `743a44a` (confirmation absolute and fixed 6% on seed 301; Week 4b fixed 5% on seed 201) reproduced every non-timing column exactly. New manifests also record `worktree_sha256` (a hash of uncommitted changes) and `rng_scheme`.
- **Verdict correction.** `e4b_confirm.py` applied the Week 4b combined rule to every comparison. Each comparison is now judged by its own declared criterion (`dgc.metrics.verdicts`, regression test `tests/test_verdicts.py`):

| Confirmation comparison (seeds 301–320, elbow k) | Δ NMI [95% CI] | Recomputed-row ratio | Criterion | Verdict |
|---|---|---|---|---|
| absolute vs fixed 6% (primary) | −0.0016 [−0.0037, +0.0005] | 0.94 | superiority | **not shown** (previously mislabelled "saves work") |
| absolute vs fixed 10% | −0.0044 [−0.0065, −0.0023] | 0.77 | non-inferiority, 0.005 | **inconclusive** |
| absolute vs its random-timing replay | +0.0477 [+0.0438, +0.0515] | 1.00 | descriptive | no verdict |

  - The primary result is not evidence of equivalence: the interval allows up to 0.0037 NMI loss.
  - The replay result supports good timing relative to a randomly shuffled *uneven* schedule. It is not a comparison with even (constant) updating.
  - Work here is recomputed node rows, not runtime.
  - Fixed 6% was the validation-selected comparator, not the best fixed policy overall.
- **Results needing reruns before reporting** (they predate the per-phase RNG, `rng_scheme` absent): E1 (2026-10-10), E2/E3 pilots and estimator selection (2026-10-12), and the original Week 4 grid (superseded by the 2026-10-13 rerun). Week 4b, the confirmation and the rerun E4/E5 grid are post-correction.

### Oracle/causal k diagnostic (protocol fixed before running)
- **Question:** is the drop from +0.027 (absolute vs fixed 5%, Week 4b, oracle k, seeds 201–220) to a tie with fixed 6% (confirmation, elbow k, seeds 301–320) due to the budget (5% vs 6%), the community-count mode, or the sequences?
- **Design:** a full factorial on identical sequences, paired by seed. Policies are fixed 5%, fixed 6% and absolute (τ = 0.1087, identical under both k modes). The k modes are oracle and elbow. The seeds are 101–110, 201–220 and 301–320, 300 runs in all. Every seed set has been inspected before, so this is diagnosis only; oracle k is diagnostic only.
- **Recorded per step:** k_t (new column `k`), selected nodes, recomputed rows, NMI and ARI.
- **Reading:** each factor's effect is a paired contrast with the other held fixed, computed within each seed set and pooled. Sequence variation is judged by whether the same contrast differs between seed sets, not by comparing different seeds directly.

### Oracle/causal k diagnostic: results (`reports/diag_kmode_*.csv`; 300 runs, commit `da07653`, 18 min on 8 of 10 cores)
Paired Δ NMI [95% CI], pooled over all 50 sequences (per-seed-set values in `diag_kmode_contrasts.csv`):

| Contrast | oracle k | elbow k | Recomputed-row ratio |
|---|---|---|---|
| fixed 6% vs fixed 5% | +0.024 [+0.021, +0.026] | +0.024 [+0.021, +0.026] | 1.06 |
| absolute vs fixed 5% | +0.023 [+0.021, +0.026] | +0.023 [+0.020, +0.025] | 1.00 |
| absolute vs fixed 6% | −0.001 [−0.002, +0.001] | −0.001 [−0.002, −0.000] | 0.94 |
| elbow vs oracle k (absolute) | — | −0.001 [−0.002, −0.000] | 1.00 |

1. **Budget, not k mode or sequences.** The gain over fixed 5% reproduces in every seed set and both k modes (+0.020 to +0.027), and so does the tie with fixed 6% (−0.003 to +0.001). The earlier weakening came from the confirmation protocol choosing 6% instead of 5% as the comparator.
2. **Elbow k costs little here:** it is wrong (9 or 11) on 3% of snapshots, and costs at most 0.002 NMI. Spearman ρ between per-sequence k error and the oracle-to-elbow NMI loss is 0.17–0.35.
3. **Sequence variation is small:** each contrast's per-seed-set means agree within their intervals.
4. **Mechanism: the generator's change demand is binary.** Every burst step moves exactly 24 nodes (`burst_fraction` 0.06 × 400), and quiet steps move none. Fixed 5% selects 20 nodes per step, so it can never catch every mover (recall on burst steps 0.83). Fixed 6% selects exactly 24 (recall 0.995). The absolute rule selects 46 at burst steps and 8 at quiet ones (recall 0.999).
   - A fixed budget equal to the peak demand therefore matches the adaptive rule's quality. Adaptivity only saves quiet-period selections (8 vs 24 per step).
   - That saving is diluted to about 6% of recomputed rows, because landmark-only work (36–48 rows per step) does not depend on the budget.
5. **Implication for the next protocol:** with constant-size bursts, a single fixed μ can be tuned to the peak demand. Whether adaptivity helps when demand varies in size and over time is the open question. That setting is chosen *after* seeing these results, so it must be pre-registered and tested on fresh seeds.

## 2026-12-14: Paper-faithful mode and GPU backend (reproduction for the supervisor)

**Why.** The supervisor asked whether the reimplementation reproduces the paper on its own datasets. The authors did not reply to our request for their data and settings, and we stopped waiting (user decision). We therefore (a) generate Birth-Death data to the paper's Appendix C with the authors' own generator binary, and (b) add a switch for each of our documented deviations, so the paper's printed choices can be run and each deviation's effect measured.

**Switches** (`DyGMFConfig`; each default is our documented choice, so every earlier result is unchanged):

| Switch | Ours (default) | Paper as printed | Source |
|---|---|---|---|
| `pmi_window` | 2 (D1 revised) | 1: printed formula, positive part | §3 |
| `centre_update` | `corrected` minimiser (P2/D4) | `printed` Eq. 7 | §4.1 |
| `readout` | `kmeans` with k_t (D2 revised) | `argmax` of C rows | Eq. 2, Alg. 1 line 20 |
| `r` | k_max | 1000 | §5 |
| `p_init` | `pmi` rows + noise (D6) | `random` | Fig. 8A |
| `eq10_form` | `factors` (first line) | `m00` (second line, printed as equal) | Eq. 10 |
| `s`, `k_max` | config | 50; elbow range not reported (we use 2–80) | §5, §5.5 |

**Not switched** (no runnable literal version, or the paper contradicts itself): raw PMI is −∞ off edges (positive part kept); Eq. 11's Q^i is dimensionally inconsistent (we use Q^j); the paper says Eq. 15 is solved by "gradient descent" and Alg. 1 loops over subsets, while we use joint multiplicative updates; §4.3 says static embeddings are fixed, but Alg. 1 line 18 recomputes C = P_y Φ_t (we follow §4.3); Alg. 1 line 3 partitions all of V_t, but §4.1 partitions only non-landmarks (s affects only the regulariser in our form); the released code's ground-truth paths are excluded.

**Data.** `scripts/cluster/gen_birthdeath_paper.sh`: N = 30,000, k = 100, maxk = 200, mut = muw = 0.2, 10 steps, community sizes 500–750 (about 49 communities, within 40–60), with 2 births and 2 deaths per step. "5% of communities" is 2.5 at about 50 communities. The authors' repository instance uses 1 birth and 1 death per step out of 499 communities (0.2%), and its topology mixing is about 0 for 99.9% of nodes, so it does not follow Appendix C either.

**Backend.** `methods/backend.py`: `backend: cupy` runs the same code on a GPU with float32 and a native k-means. The CPU default is unchanged, which was checked two ways:
- Outputs are identical to commit `c316d85` on 5 configurations (lookahead and causal, s > 1, T = 1, adaptive budget).
- A saved post-freeze diagnostic run (`e4b_x_diag_elbow_absolute`, graph seed 313) reproduces in all 31 non-timing columns.

The GPU path has **not yet been run**, since there is no CUDA here. `scripts/cluster/gpu_smoke.py` must pass before the study.

**Study** (`scripts/cluster/repro_deviations.py`, 45 runs): faithful, five single reverts, ours, the Eq. 10 second-line form, and ours with oracle k (diagnostic), on 5 generated datasets. The comparison point is Table 2, Birth-30K: NMI 99.9, NF1 90.2. §5 names Birth-Death-30K as the tuning set, and Table 2 reports Birth-30K. Whether the same generated instances were reused for evaluation is not stated (corrected after review; see below). A CPU dry run on the repository subsample checked only the wiring; its numbers are not results.

## 2026-12-14 (later): External review of the paper-printed mode, and fixes

An external reviewer (another LLM, given the briefing `~/Downloads/paper_faithful_review_briefing.md`) found two implementation problems and several remaining differences. **Verdict adopted:** this is *a paper-based reimplementation with documented interpretations*, not an exact reproduction, so the variant formerly called "faithful" is now "printed". Each finding was checked against the code before fixing.

**Fixed:**
1. **Inconsistent `eq10_form: m00`.** The Q update still used C Ψ = P Φ Ψ for dynamic rows. Dynamic rows now use P M00 in m00 mode. Static rows have no P, so they keep C Ψ. A test checks the code against updates written directly from Eq. 10's second line.
2. **Static nodes promoted to landmark were reinitialised** (`_factorise`). A static node newly selected as a landmark had no stored Φ/Ψ, so it was re-estimated and its embedding changed, contradicting §4.3.
   - New switch `promoted_landmarks`: `keep` fixes its Φ row to its stored embedding and estimates only its Ψ column. `reinit` is the earlier behaviour and stays the default, so the frozen evidence reproduces.
   - A test checks that every static node keeps its exact embedding under `keep`, and fails under `reinit`.
   - **This is the "landmark-only work" of the 2026-10-15 evidence report.** On one Part 4b sequence (absolute rule, seed 301), `keep` cut recomputed rows from 52.7 to 15.2 per step and landmark-only rows from 37.4 to 0, with NMI 0.9712 → 0.9773. That is one sequence only, but the October conclusion that budget-independent landmark work dilutes adaptive savings must be revisited before Part 3.
3. **Regulariser scope.** New switch `bcr_scope`. `nonlandmarks` splits all non-landmarks into the s subsets (§4.1). Frozen static rows then shape each subset's Laplacian, and only dynamic rows receive the penalty. `dynamic` (default) is our earlier choice.
4. **Stale distances** in `temporal_centres` when `max_iter` is reached: distances are now recomputed after the last centre update. This only matters when the loop doesn't converge. (Round 3: this changed the default path, so it is now the switch `centre_distances`, default `stale`.)
5. **Printed Eq. 7 now uses a global λ** after the first snapshot. An absent node's m_{t−1} row is zero. Ours keeps λ = 0 for absent nodes.
6. **Labels no longer choose the node set.** New `include_unassigned` for full Birth-Death graphs: the method sees every node in the edge files, and unlabelled nodes are only left out of scoring. NF1 now scores only labelled nodes (no change when every node is labelled).
7. **Study design** (`scripts/cluster/repro_deviations.py`):
   - Both directions: printed with one of our choices, and ours with one printed choice.
   - r tested on its own; the regulariser scope added as a sixth choice.
   - Both bases use `promoted_landmarks: keep`.
   - 5 datasets × 2 algorithm seeds, so data and algorithm randomness are separate.
   - 16 variants, 160 runs in all.
8. **Data checks.** `scripts/cluster/check_birthdeath.py` reports realised communities, degrees, mixing, coverage and the birth/death rate. On the authors' repository instance, realised mixing is **0.000** (no edges between communities), mean degree is 39 and the event rate is 0.2%. 2 births/deaths of about 50 communities is about 4%, and 3 about 6%; neither is exactly 5%.
9. **SLURM:** `logs/` must exist before `sbatch`.

**Documented, not changed:**
- **The optimiser is ours.** It uses multiplicative updates, joint over subsets, a fixed iteration count, and F refreshed every 5 iterations with degrees frozen between refreshes (a surrogate, not exact optimisation of Eq. 16). The paper gives no update rules, step sizes or convergence test.
- Positive-part PMI is an interpretation.
- Random P in printed mode is an interpretation of Fig. 8A.
- Eq. 11 with Q^j is a dimensional correction.
- The paper's seed protocol is unknown.

**Regression checks after the fixes** (defaults):
- Before/after dump on 5 configurations: identical, apart from the new `n_promoted_static` column, which is 0.
- Saved post-freeze run `e4b_x_diag_elbow_absolute`: identical in all 31 non-timing columns.
- E1 Birth-Death config: identical between `c316d85` and the changed code, and the dataset hash is equal.
- All 132 tests pass.

## 2026-12-14 (round 3): Second external review, and fixes

The reviewer checked the round-2 code (`~/Downloads/paper_printed_review_briefing_round2.md`) and confirmed F1, F2, F3, F5, F6 and F8 independently, with numerical checks. Their verdict: suitable for the controlled study once the points below are fixed. Each was checked against the code first.

**Fixed:**
1. **Attachments out of date.** The standalone `dygmf.py` and `repro_deviations.py` sent with round 2 were the round-1 copies (the Downloads folder still held them). From now on, every briefing lists the SHA-1 of each file it covers.
2. **The stale-distance fix (round 2, item 4) silently changed the default.** It now sits behind a switch, `centre_distances`: `stale` (default) is the earlier behaviour, so the claim that every frozen configuration reproduces holds again; `fresh` is the fix, and both study bases use it.
3. **`centre_update` changed two behaviours.** The missing-history policy is now its own switch, `absent_lambda`: `zero` (ours, default) gives nodes absent at t−1 λ = 0, and `global` (the literal print) uses one λ after the first snapshot. It is a seventh studied choice: 18 variants, 180 runs.
4. **Dataset checker.** It now reads the data through the loader with `include_unassigned`, so its statistics cover the node set the method processes, including isolated labelled nodes (now counted). It now also flags node count (±2% of 30,000), snapshot count (10), coverage below 95%, and the birth and death rates **separately** (each 3–7%), so excess births can't hide too few deaths. It exits non-zero on any flag.
5. **Ψ work is counted.** New diagnostic `n_psi_estimated`: every non-fixed landmark's Ψ column, including promoted static landmarks under `keep`.
6. **The M00 variant is renamed** `printed_eq10_m00_hybrid`. Static rows keep CΨ because we store only C for them, not P; that follows from our stored-state design and is not a property of the paper.

**Wording for the thesis (adopted):**
- The optimiser is "a heuristic alternating optimisation scheme using frozen-degree penalties", not a "surrogate"; no descent guarantee is claimed.
- It "targets the global non-landmark reconstruction loss"; minimisation and convergence are not established.
- Data: "all edge-file nodes are retained; community memberships additionally supply isolated labelled nodes".
- r is capped at the **first** snapshot's landmark count, then kept fixed.
- NMI and ARI were already restricted to labelled nodes (`metrics/partition.py`, `_aligned` iterates over the reference partition); NF1 was fixed in round 2.

**The 52.7 → 15.2 finding, qualified.** The reduction is real for **C rows re-estimated**: the fix keeps rows that previously changed by mistake. It does not show an equal saving in computation: Ψ columns are still estimated, and the landmark loop computes the full `new_phi` and `new_psi` products before keeping the selected rows. The October landmark-overhead conclusion must be re-evaluated with runtime and `n_psi_estimated`, not with row counts alone.

**Regression checks** (defaults): before/after dump on 5 configurations identical apart from the new diagnostics `n_promoted_static` and `n_psi_estimated`; saved run `e4b_x_diag_elbow_absolute` identical in all 31 non-timing columns; 140 tests pass; ruff clean.

## 2026-12-14 (round 4): Third review: go for a GPU pilot, two validation fixes

The reviewer checked the round-3 sources (all 13 SHA-1s matched), confirmed R1–R3 and R5–R9 independently, and found no further method-level blocker. Verdict: **go for a GPU pilot; hold the 180-run submission** until the two points below are fixed. Both are now fixed.

1. **The dataset checker averaged over snapshots.** Sequence means (which also skip NaN) let through one snapshot with missing mixing, mean degrees of 50 and 150 that average to 100, and birth rates of 0% and 8% among 4%s. Every tolerance is now applied **per snapshot** (birth and death rates **per transition**, the first snapshot excluded because it has none), missing mixing fails, and each flag names the time steps. A parametrised test reproduces the reviewer's three cases. The tolerances are our screening choices, not the paper's.
2. **The GPU pilot ran only 2 snapshots**, so no interior snapshot held t−1, t and t+1 together, and the full Eq. 14 lookahead memory pattern was never exercised. `gpu_smoke.py` Part 2 now runs at least 3 snapshots (`--snapshots`, default 3) for **both** PRINTED and OURS (OURS's PMI window 2 adds a dense n × n product). It reports per-snapshot time labelled first/interior/last, and a full-run estimate of first + (n − 2) × mean interior + last, plus observed overhead (replacing "about 5×"). Memory is reported as estimates (CuPy pool size and device memory in use after the run), not a measured peak.

**Also added:** diagnostic `centre_loop_capped` (1 when Eq. 6's loop stopped at `kmeans_iter` without converging), as the reviewer suggested, to show how often `centre_distances` matters. `temporal_centres` takes an optional `info` dict for this; its return value is unchanged.

**Wording correction (§4 Q2 of the round-3 briefing):** under `absent_lambda: global`, a new node's zero m_{t−1} row adds m_t to the centre's numerator and 1 + λ to its denominator for a fixed assignment. The effect on a multi-node centre is collective, so it must not be described as the whole centre shrinking by 1/(1 + λ).

**Reviewer's answers recorded:** the checker tolerances are acceptable as declared screening tolerances; `corrected + global` is a meaningful single-choice variant; `centre_distances: fresh` belongs in both bases; nothing else blocks the study once the pilot passes. Matching the published numbers remains an empirical question, and poor printed results would not by themselves invalidate the published method.

**Regression checks** (defaults), against a checkout of `c316d85`: 6 configurations, now including one that hits Eq. 6's cap at every step (`kmeans_iter: 1`), are identical apart from the new diagnostics `n_promoted_static`, `n_psi_estimated` and `centre_loop_capped`. This shows directly that the `stale` default reproduces the old behaviour at the cap. Saved run `e4b_x_diag_elbow_absolute` is identical in all 31 non-timing columns. 144 tests pass; ruff and pyright are clean on `src` and `scripts/cluster`.

## 2026-12-15: First cluster run: data accepted, GPU memory and k-means fixed

**Cluster.** CCDS TC1, partition `UGGPU-TC1`, Tesla V100-PCIE 32 GB. The system Python is 3.9, so the venv is built on the `python/3.12` module (the job script loads it). CuPy 14.2 (`cupy-cuda12x`) found the node's CUDA without NVIDIA pip wheels.

**Data (5 sequences, `gen_birthdeath_paper.sh`, seeds 1–5): accepted, with one recorded departure.** Recorded before any experiment ran, as the reviewer required.
- Met at every snapshot: mean degree 99.3–99.9 (target 100), maximum degree 200, realised mixing 0.2, 48–49 communities (40–60), coverage 100%, no isolated nodes, 10 snapshots. Birth and death rates are each 4.1–4.2% at every transition (target 5%; 2 events of ~48 communities).
- **Departure: the node count shrinks**, from 30,000 at t = 0 to 24,580–25,368 at t = 9 (about 2% per step). The generator removes the members of dying communities and gives newborn communities nodes taken from existing ones, so the graph loses nodes every step. Appendix C gives 30K vertices without saying whether that holds per snapshot. We read it as the initial size, and describe the benchmark as "30,000 nodes at t = 0, shrinking to about 25,000". The checker's node-count flag (±2% of 30,000 at every snapshot) is therefore expected and accepted. No generator setting was tuned on clustering results.

**GPU pilot, first attempt: two problems.**
1. **Out of memory** at the first interior snapshot (30.6 GB allocated). At an interior snapshot the code held about 9 dense n × n matrices (3.35 GiB each at 30K in float32): the adjacency and PMI of t−1, t and t+1, an aligned copy of each adjacency, the PMI's working copies, and Eq. 14's n × n mean-row and nearest-centre matrices.
2. **Smoke Part 1 "FAIL"**: per-snapshot NMI of the GPU path differed from the CPU default by up to 0.125 at one snapshot. The GPU matched its CPU twin (float32, native k-means) exactly, so the GPU port was right; the difference came from the native k-means. Locally, float32 had no effect at all, and every difference came from the native k-means against scikit-learn's.

**Fixes.**
- **Lean memory mode** (`lean_memory`, on automatically for `backend: cupy`, off otherwise):
  - frames store edge lists, not dense adjacencies (`_Frame.adj` and `aligned_adj` rebuild them with identical 0/1 values);
  - the PMI is computed in place (identical values: tested against the out-of-place formula for T = 1 and 2);
  - the previous snapshot's PMI is dropped once the current frame exists;
  - the t+1 frame is built before any adjacency is materialised;
  - Eq. 14, squared distances and k-means' tolerance scale work in row blocks (2,048 rows), with no full-size temporaries;
  - `reindex` copies in row blocks (exact).
  - Measured peak, with tracemalloc on a 2,400-node graph with blocks scaled to the 30K proportion, over 3 snapshots: **5.7 units (PRINTED) and 5.6 (OURS)**, down from about 10. That is about 19 GiB at 30K nodes. Lean mode changes only the order of floating-point work: NMI equal to the default on 72/72 CPU snapshots tested.
- **Native k-means seeding is now greedy k-means++**, as scikit-learn's is (2 + ln k candidates per step, keep the one that most lowers the potential). Its inertia now matches scikit-learn's: mean ratio 1.0000 on PMI matrices and on overlapping blobs (40 seeds each). The remaining per-snapshot NMI differences come from different random draws. Over 20 small sequences × 2 seeds, mean NMI is 0.015 lower with the native k-means (paired SE 0.005, optimistic because snapshots within a sequence are correlated), while scikit-learn against itself with another seed differs by 0.006. **Every study variant uses the native k-means, so comparisons within the study are unaffected.** Comparisons with our earlier CPU results carry this small difference, and the write-up must say so.
- **Smoke Part 1 now checks the right things:** (a) GPU against its CPU twin, per-snapshot NMI within 0.02; (b) native k-means on the GPU reaches scikit-learn's inertia within 1%. The CPU default is printed for information only.
- **Bug found by the saved-run check:** frames held the array module, so run checkpoints (which pickle the method state) failed. Frames now store the backend name. New test: the method state pickles.
- **Regression tools are now in the repo** (`scripts/dev/equivalence_dump.py`, `scripts/dev/rerun_saved.py`), since the scratch folder is cleared between sessions.

**Regression checks** (defaults): identical to `c316d85` on 6 configurations, including one that hits Eq. 6's cap at every step; saved run `e4b_x_diag_elbow_absolute` identical in all 31 non-timing columns; 153 tests pass; ruff and pyright clean.

## 2026-12-15: Landmark-fix recheck of the October budget conclusion (protocol fixed before running)

**Question.** The October diagnosis (2026-10-15, item 4) concluded that the absolute rule's saving over fixed 6% is "diluted to about 6% of recomputed rows, because landmark-only work (36–48 rows per step) does not depend on the budget". That landmark-only work was mostly the promoted-landmark bug (2026-12-14). With the bug fixed: (1) does quality change; (2) how large is the adaptive rule's saving in recomputed rows; (3) does any saving show up in **runtime**, which October never measured?

**Design.** The October diagnostic, unchanged except for one factor: `promoted_landmarks` ∈ {`reinit` (October), `keep` (fix)}.
- Policies fixed 5%, fixed 6% and absolute (τ = 0.1087, as in October).
- Elbow k only (causal).
- Seeds 101–110, 201–220 and 301–320, paired by seed: 2 × 3 × 50 = 300 runs.
- Everything else as in `configs/e4b_mixed.yaml`; `centre_distances` stays `stale`, so only the landmark fix changes.
- Runs are interleaved, so both arms of a seed run under the same machine load. One thread per run.

**Sanity check (must pass before any reading).** The `reinit` arm must reproduce the October elbow-k runs (`reports/diag_kmode_runs.csv`) exactly in NMI, recomputed rows, selections and landmark-only rows.

**Recorded per run** (steps t ≥ 1):
- mean NMI;
- recomputed rows, selected rows, landmark-only rows, Ψ columns estimated (`n_psi_estimated`);
- seconds in the factorisation phase (`time_cluster`) and in all phases.

**Readings** (paired over the 50 sequences, 95% t-intervals; this is diagnosis, since every seed set has been inspected before):
1. **Fix effect, per policy:** `keep` vs `reinit` in NMI, recomputed rows and factorisation time.
2. **Adaptive saving under the fix:** absolute vs fixed 6% and vs fixed 5% in NMI, recomputed-row ratio, factorisation-time ratio and total-time ratio, set beside the same contrasts under `reinit`.
3. **Interpretation rule, fixed now.**
   - The October dilution claim is **overturned** if, under `keep`, absolute vs fixed 6% has a recomputed-row ratio at or below 0.85 **and** the NMI interval excludes losses larger than 0.005 (lower bound above −0.005).
   - Whether that saving reaches runtime is reported **separately**, from the factorisation-time ratio. Timing is not used for the overturn decision, because it is noisier and depends on the machine.
   - If the row ratio stays above 0.85, the dilution claim stands (with the bug fixed).

### Landmark-fix recheck: results (`reports/recheck_landmarks_*.csv`; 300 runs, 8 parallel jobs, one thread each)

**Sanity check passed:** the `reinit` arm reproduces all 150 October elbow-k runs exactly (NMI, recomputed rows, selections, landmark-only rows).

| Contrast (paired, 50 sequences) | Δ NMI [95% CI] | Recomputed-row ratio | Factorisation-time ratio |
|---|---|---|---|
| keep vs reinit, fixed 5% | −0.040 [−0.045, −0.035] | 0.33 | 0.999 |
| keep vs reinit, fixed 6% | +0.005 [+0.002, +0.007] | 0.37 | 0.998 |
| keep vs reinit, absolute | +0.007 [+0.005, +0.009] | 0.33 | 0.996 |
| reinit: absolute vs fixed 6% (October) | −0.001 [−0.002, −0.000] | 0.94 | 0.98 |
| **keep: absolute vs fixed 6%** | +0.001 [−0.001, +0.003] | **0.84** | 0.98 |
| keep: absolute vs fixed 5% | +0.069 [+0.062, +0.076] | 1.01 | 0.98 |

1. **Pre-declared rule: the October dilution claim is overturned**, narrowly. Under `keep`, absolute vs fixed 6% has a row ratio of 0.843 (threshold 0.85), and the NMI interval's lower bound is −0.0009 (threshold −0.005). The fix removes all landmark-only work (about 1,970 rows per sequence, two-thirds of the recomputed rows), so the adaptive rule's quiet-period saving now shows: 16% fewer rows at equal quality.
2. **The bug was masking an under-sized budget.** With the fix, fixed 5% loses 0.040 NMI. The spurious landmark re-estimation had been refreshing some of the movers that 5% (20 nodes) cannot cover (24 movers per burst). Fixed 6% and absolute gain slightly (+0.005, +0.007). The gap between the adaptive rule and an under-sized fixed budget therefore triples: from +0.023 to +0.069.
3. **Runtime does not follow the row counts.** Removing two-thirds of the recomputed rows changes factorisation time by 0.2–0.4%, and absolute vs fixed 6% saves about 2% of factorisation time against 16% of rows. At this size (400 nodes), factorisation time is almost entirely fixed cost: the landmark products, and the Q update over all non-landmarks, do not depend on how many rows are selected. **Selective updating saves rows, not time, in the current implementation.** Timing caveat: these runs shared the machine 8 ways; the paired, interleaved design makes the ratios usable, but Stage 1 profiling must confirm them on a quiet machine and at larger sizes.

**Consequences.**
- From Part 3 onwards, `promoted_landmarks: keep` should be the default for new studies. The frozen October evidence stays reproducible with `reinit`.
- E5 (cost-aware selection) cannot show runtime gains while the per-step cost is fixed. Stage 1 of the E5 draft (`docs/e5_protocol_draft.md`) now has early evidence that gate G1 fails in its current form. A reframing (cost classes, a cost structure where selection changes the work, or allocation over time) has to be decided before E5's protocol is fixed.


## 2026-12-15: GPU pilot, cluster limits, and a reduced study

**Pilot (job 76279, Birth-Death seed 1, first 3 snapshots at 30K).**
- Part 1 passed: GPU and CPU agree exactly (max |ΔNMI| = 0.0000), and GPU native k-means inertia is within 0.3% of sklearn's.
- Estimated full run (10 snapshots): 158 min printed, 139 min ours. Memory (CuPy pool, an estimate): 21.1 GiB printed, 29.2 GiB ours (pmi_window 2 adds an n×n matrix) of 32 GiB.
- **NMI falls over time in both bases**: printed 0.689, 0.603, 0.550; ours 0.993, 0.834, 0.720. Elbow k stays at 43–50 (truth 48–49), so k is not the cause. The paper reports 99.9 mean NMI. To be checked from stage A's full 10-snapshot curves, and on smaller graphs from the same generator, before stage B.

**Cluster limits.** The account is on QOS "normal": 2 submitted jobs, 1 GPU, 6 h per job per user. A SLURM array does not fit (each task counts as a job), so `repro_chain.sbatch` runs one task per job and queues its own successor. With one GPU, the full 180-run design is about 470 GPU-hours (about 20 days).

**Decision: run a reduced study.**
- Stage A, unchanged: both bases, 5 datasets × 2 algorithm seeds (20 runs, about 2–2.5 days).
- Stage B, reduced: the 16 other variants on 5 datasets with algorithm seed 101 only (80 runs, about 9 days; `stage_b_tasks.txt`). Ordered dataset by dataset, so stopping after datasets 1–3 (48 runs, about 5 days) still leaves a balanced design.
- Each variant is compared with its base on the same dataset and seed (5 pairs, or 3 if cut short). Algorithm-seed spread is estimated from the bases only, which have both seeds.
- Stage B starts only after stage A has been inspected (the NMI drop above).

### NMI fall: first checks
- Stage A task 0 (printed, dataset 1, seed 101) over all 10 snapshots: 0.687 0.599 0.539 0.489 0.446 0.416 0.391 0.371 0.354 0.344. The fall continues at every step.
- Small CPU check (bundled Birth-Death, 10 communities, about 2.5K nodes, no unassigned nodes): printed 0.572 → 0.524, ours 1.000 → 0.989 over 10 snapshots. Only a slow drift, so the collapse needs the full 30K graph (48 communities, mixing 0.2).
- Diagnostic on the GPU: `ours_mu1` and `printed_mu1` (tasks 180 and 190, dataset 1, seed 101) update every node at every snapshot. If the fall disappears, it comes from carrying static rows over between snapshots; if it stays, from the per-snapshot factorisation itself. They run straight after `ours` (task 10), via `stage_a_order.txt`.

## 2026-12-16 — E8 real graph pilot protocol, fixed before running

**Question.** How well does causal selection preserve agreement with known school classes
on a real contact graph? Does the threshold calibrated on planted graphs transfer?

**Data.** Use the [SocioPatterns 2013 high school sensor contacts](https://sociopatterns.org/datasets/high-school-contact-and-friendship-networks/)
from [Mastrandrea, Fournet and Barrat (2015)](https://doi.org/10.1371/journal.pone.0136497).
The compressed file has SHA-256 `ecf4a90312c8d72057f72e936c366b470e63876da7db846300044795f045e2ea`.
Use all five observed days in Europe/Paris, ordered by interval end date. The first day
starts at noon. Keep participants with contacts that day and stable anonymous IDs.
Use one unweighted undirected edge per distinct pair per day. Class labels are for
evaluation only. They measure class agreement and give no reference for social events.

**Design.** One graph sequence, five paired algorithm seeds (101–105), one CPU thread.
Use elbow k (2–20), r = 20, 100 iterations, retained promoted embeddings and fresh
centre distances. Compare causal community profiles at 16% against random selection
at 16%, lookahead Eq. 14 at 16%, full updating and daily Louvain. Also compare the
profile at 6% with the absolute rule using the frozen threshold 0.1087186679325281
from `reports/e4b_confirm_selection.json` and the existing 2% and 60% caps.
Initialise all nodes on day one. Later arrivals and returns are mandatory.

**Decision rule.** Average days 2–5 equally within seed, then average seeds. Report
class NMI, adjusted Rand index, modularity and updated fraction including mandatory
nodes. Record day one separately. Compare profile and random by paired NMI differences.
Call the adaptive transfer promising only if mean NMI is within 0.005 of fixed 6% or
higher and total recomputed rows fall by at least 15%. Report cap hits. These are
exploratory comparisons on one school. Seeds measure algorithm variation. No timing
or event recovery claims. Keep Birth-30K separate.

## 2026-12-16 — E8 preliminary results on one school

The [daily results](../reports/e8_highschool_daily.csv) cover 35 runs and 175 daily
outputs. The 188,508 contact records cover 327 students in nine classes.
Daily graphs contain 312, 310, 303, 295 and 299 active students respectively.
All 35 manifests share graph hash `caee4990ace7d02ebe3abab57ff434c59348b36729273b4b48beafaf1e62d977`.
An independent pass over the raw pairs and saved labels reproduced every daily NMI.

Day one mean NMI was 0.9417 for every DyG-MF policy and 0.9603 for Louvain.
The table averages days 2–5. Updates count all recomputed nodes, including arrivals.

| Policy | Class NMI | Adjusted Rand | Modularity | Updated |
|---|---:|---:|---:|---:|
| Causal profile 6% | 0.9246 | 0.8902 | 0.6460 | 11.11% |
| Causal profile 16% | 0.9160 | 0.8605 | 0.6413 | 21.14% |
| Random 16% | 0.9310 | 0.8971 | 0.6466 | 21.14% |
| Lookahead Eq. 14, 16% | 0.9351 | 0.9149 | 0.6495 | 21.14% |
| Adaptive profile | 0.9228 | 0.8645 | 0.6513 | 55.61% |
| Full DyG-MF | 0.9434 | 0.9162 | 0.6740 | 100% |
| Daily Louvain | 0.9312 | 0.8535 | 0.6858 | 100% |

**Selection.** At 16%, profile minus random NMI was −0.0149, −0.0113, −0.0213,
−0.0244 and −0.0030 across seeds 101–105. Both updated 255 node rows per seed.
School classes stay fixed while interactions vary. A change in contacts may reflect
the daily timetable even when students keep the same class. This is a possible
explanation to investigate.

**Budget.** The adaptive threshold failed the workload criterion. Mean NMI was within
0.005 of fixed 6%, but the adaptive policy updated 670.4 rows per seed versus 134.
It reached the upper cap on one of 20 seed-day comparisons. These observations cover
one week at one school. They leave performance under actual membership changes open.

![Pilot comparison of class agreement and work](../reports/figures/e8_highschool.png)

**Reproduction.** Run these commands at the repository root in the project environment.
The pilot checks the downloaded archive against the hash above.

```bash
mkdir -p data/sociopatterns
curl -fL https://sociopatterns.org/assets/data/HighSchool2013_proximity_net.csv.gz -o data/sociopatterns/HighSchool2013_proximity_net.csv.gz
.venv/bin/python scripts/e8_highschool.py
```

## 2026-12-22 — Birth-30K Stage A diagnostics

TC1 at 14:17 SGT showed an empty queue, done markers for 0–19, 180, 190 and 200,
and an empty failed directory. The three per-snapshot CSV blocks were identified
from the order of the three directory arguments in the supplied terminal transcript.
Their lengths, update counts and readouts agree with the expected variants. Run
manifests were not included. [Extracted rows](../reports/bd30k_stage_a_diagnostics.csv)

| Task | Updates | Snapshots | Mean NMI | Last observed NMI |
| --- | --- | ---: | ---: | ---: |
| 180, corrected | All nodes | 10 | 0.99589 | 0.98998 at t9 |
| 190, printed | All nodes | 10 | 0.73102 | 0.75293 at t9 |
| 200, corrected mover oracle | 16% selected plus mandatory arrivals | 3 | 0.99753 | 0.99478 at t2 |

On the nine transitions of this sequence, ceil(0.16 × active nodes) exceeded the
observed mover count by 619–839 slots. In the oracle pilot every mover was selected:
4,022 of 4,726 slots at t1 and 3,871 of 4,641 slots at t2. In addition, 171 nodes
required mandatory updates at t2. Oracle and corrected full-update t0 scores match
exactly. High early oracle NMI supports investigating the label-free ranking first.
It leaves later oracle performance and generalisation across datasets open.

**Baseline check.** The review brief lists corrected dataset 1, seed 101 at 0.992
initial NMI, whereas tasks 180 and 200 start at 0.997868. Check task 10's original
CSV and compare the manifests' seeds, dataset hash, config and commit before reporting
a paired effect. Use its selection recall to test how many movers Eq. 14 misses.
The full-update run's recall of one is automatic. Hold Stage B and the warm-start
pilot pending this check.

## 2026-12-22 (later) — Matched baseline check: Eq. 14 ranking is close to random at 30K

**Source.** `~/Downloads/round4_results.tar.gz` from TC1 (23 runs: manifests, per-snapshot
CSVs, summaries and chain logs). Selection rows for `ours`, `ours_mu1` and the mover
oracle: [bd30k_selection_matched.csv](../reports/bd30k_selection_matched.csv), built with
`scripts/cluster/selection_report.py`.

**Baseline pairing resolved.** Task 10 (`ours`, dataset 1, algorithm seed 101, run
`bc00704146044aa2ac7f372ad625dc6b`) starts at NMI 0.997868, identical to tasks 180 and 200. The
0.992 in the review brief is `ours` on dataset 1 with algorithm seed **102** (0.992290). All
three runs share dataset hash `71f62bc1…`, seeds and every method parameter except the one
under test (`mu: 1.0` for 180, `mover_oracle: true` for 200). Caveat: task 10 ran at commit
`8a5692e`, tasks 180 and 200 at `cafcc9c`; all cluster manifests are `code_dirty: true`
(untracked files on the cluster checkout). The Round 4 changes leave defaults unchanged
(tests), and the identical t0 NMI is consistent with that.

**Paired result (dataset 1, seed 101).**

| t | Movers | Slots | Eq. 14: movers selected | Eq. 14 recall | Random recall | Oracle recall | NMI Eq. 14 | NMI oracle |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 4,022 | 4,726 | 761 | 0.189 | 0.160 | 1.000 | 0.836 | 1.000 |
| 2 | 3,871 | 4,641 | 748 | 0.193 | 0.161 | 1.000 | 0.725 | 0.995 |

- `n_missed_budget` is 0 at every transition; all misses are ranking misses (3,261 at t1,
  3,123 at t2, 2,596–2,955 later).
- Across all 10 `ours` runs (5 datasets × 2 seeds), Eq. 14 recall is 0.18–0.22 at every
  transition, against 0.16 expected from random selection. **At 30K, Eq. 14 selects
  movers barely better than chance.**
- Edge churn is 0.94 at every transition while about 15% of nodes move. Working
  hypothesis (not yet tested): with almost every edge redrawn, Eq. 14's topology term is
  large for nearly every node, so it ranks by degree or noise rather than by membership
  change. `score_diagnostic.py` (`degree_rho`, AP) tests this directly.
- In the oracle at t2, raw landmark cosine is 0.396 against 0.723 after column matching,
  so re-estimated axes were permuted even when selection was perfect. NMI held over two
  transitions; whether this matters over ten is open (H2).

**Verdict (scoped).** On this sequence the decline at t1–t2 is explained by poor ranking,
not by budget size: the budget covered every mover, Eq. 14 found about 19% of them, and
selecting them all kept NMI at 0.995+. Open: oracle behaviour beyond t2, other datasets for
the oracle, and whether a label-free score can close the gap.

**Next.** Run `score_diagnostic.py` on dataset 1 (GPU, no factorisation) to rank Eq. 14,
its two terms, the PMI variant, random and the causal community-profile score by mover
recall and AP. Tasks 210/220 and Stage B stay on hold until then.

## 2026-12-23 — Score test bench on Birth-30K: the causal profile finds the movers, Eq. 14 ranks by degree

**Run.** TC1 job 76605, commit `49d46af`, `score_diagnostic.sbatch 1` (dataset 1, algorithm
seed 101, frames t0–t3, no factorisation). [Rows](../reports/bd30k_score_diagnostic_seed1.csv).
Slots are ceil(0.16 × active nodes); unlabelled nodes compete for them as in the experiment.

| Score | Recall t1 | Recall t2 | AP t1 | AP t2 | Spearman with degree (t1) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Eq. 14, original (lookahead) | 0.189 | 0.193 | 0.175 | 0.148 | 0.96 |
| Eq. 14, topology term only | 0.182 | 0.192 | 0.164 | 0.173 | 0.99 |
| Eq. 14, centre-shift term only | 0.211 | 0.210 | 0.190 | 0.155 | 0.92 |
| Eq. 14, PMI centre term | 0.569 | 0.591 | 0.544 | 0.561 | −0.49 |
| **Causal community profile** | **0.998** | **0.999** | **0.999** | **0.999** | −0.51 |
| Profile on reference t-1 labels (diagnostic ceiling) | 1.000 | 1.000 | 1.000 | 1.000 | −0.50 |
| Degree | 0.152 | 0.164 | 0.134 | 0.136 | 1.00 |
| Random | 0.158 | 0.150 | 0.137 | 0.131 | 0.01 |

- The offline recall of Eq. 14 (0.189, 0.193) matches its in-run recall in task 10 exactly,
  so the bench reproduces the experiment's selection.
- **Eq. 14 ranks by degree** (ρ = 0.96 at t1). With 94% of edges redrawn per snapshot its
  topology term is large for every node and scales with degree; the hypothesis of
  2026-12-22 is confirmed on this dataset. Its recall is within 3 points of random.
- Computing the centre term on PMI rows (task 220's change) lifts recall to 0.57–0.59, so
  the representation mismatch is real but is not the whole failure.
- **The causal community profile, which never sees t+1 or any label, selects 99.8–99.9%
  of movers**, within 0.2 points of the same score fed reference labels. Its t-1 labels
  here are the previous frame's nearest-centre partition, a stand-in for the method's
  previous output.

**Caveats (do not drop when reporting).**
- One dataset, two transitions, selection only: NMI is not measured here.
- In a real run the profile's t-1 labels are the method's own previous output. If those
  degrade, the profile degrades with them; only a full run shows whether the loop holds.
- The benchmark favours the profile. The generator redraws edges from current
  memberships, so a node's neighbour-community mix directly reveals its new community.
  On the high-school pilot (2026-12-16) the profile lost to random at 16%. The finding is
  benchmark-specific until shown elsewhere.

**Next.** A full 10-snapshot causal run with the profile scorer at μ = 0.16 on dataset 1,
seed 101, paired with task 10 and task 180. The GPU backend currently supports only the
eq14 and random scorers, so the profile needs a sparse GPU-safe path first.

## 2026-12-23 (later) — Full causal community-profile pilot protocol

**Archive check.** The run ID for task 10 in the 22 December matched baseline entry
was transcribed incorrectly. Its manifest in `~/Downloads/round4_results.tar.gz`
identifies `f6a45036bddd46c5b0d1d6da09187e09` (dataset 1, algorithm seed 101).
The initial and final NMI are 0.997868 and 0.344050. Task 180 ends at 0.989983.
The matched CSV is correct. All three diagnostic manifests record dirty worktrees;
the cause of each dirty status cannot be established from the manifests alone.

**Question.** Can the existing causal community profile maintain clustering quality
over a full sequence when it uses its own past clustering predictions? The score
bench used a nearest-centre partition at t−1. It does not test feedback from the
factorisation's predictions. Prioritise testing this existing score before designing
a new classifier. Keep selection as the primary research contribution, adaptive
budget calibration as secondary, and runtime savings as a measured outcome.

**Design.** Append `ours_causal_profile` (task 230) using all ten snapshots of
Birth-30K dataset 1, algorithm seed 101. Use the task 10 method parameters, including
elbow k, retained promoted landmarks, fresh centre distances, per-phase RNG, native
k-means, float32, and μ = 0.16 fixed budget with mandatory arrivals in addition.
Use `dygmf_causal` and `scorer: profile`. The score computes Jensen–Shannon divergence
between neighbour-community profiles on aligned host sparse adjacency matrices.
The partition used for both profiles is the method's own t−1 read-out. Ground truth
is evaluation-only. On CuPy the profile uses no dense scoring adjacency or EWMA
history. Existing NumPy runs retain their dense path by default; `profile_sparse`
allows an explicit CPU comparison of the two implementations.

**Decision rule, fixed before submission.** First check all ten snapshots, matching
dataset hash and seeds, t0 NMI within 0.001 of task 10, `available_at = t`, matching
selected slots and total updated rows for t1–t9 against task 10. Investigate any
inconsistency before interpreting the comparison. Report NMI, ARI, NF1, mover recall,
updated fraction and timings at every snapshot. For the main quality comparison
average t1–t9 equally. Task 10 has mean NMI 0.537882 and task 180 has 0.995666
over these transitions. The pilot is promising if it closes at least half that gap
(mean NMI ≥ 0.766774) and at least half the final-snapshot gap (t9 NMI ≥ 0.667017).
Call the quality near full updating if the mean and t9 NMI are each within 0.02
of task 180. Report both thresholds even if they are missed. Inspect recall and
coordinate agreement to distinguish a decline in ranking quality from drift after
selection. These are exploratory decision thresholds for one previously inspected
dataset and seed. The oracle reference applies only to the first two transitions.

**Follow-up.** Stop after this one pilot to inspect results. A sustained gain warrants
a fixed-protocol comparison on separate sequences, including causal Eq. 14 and
random at equal budgets and a real graph. A weak result warrants investigating the
profile's feedback and confidence before choosing features for a learned score.
Synthetic training labels, if used later, must remain outside the deployment graphs.
The school pilot already shows that strong planted-graph recall cannot establish
real-graph performance. Calibrating the adaptive threshold on an initial window is
a hypothesis to test. Hold tasks 210/220 and the full Stage B grid.

## 2026-12-23 — High-school pilot has no movers

The loader gives each student one class for the whole week (conflicting classes are an
error), so the reference partition never changes: `n_changed` is 0 on all four transitions
in all 35 pilot runs, while edge churn is 0.71–0.75. The pilot therefore tests stability
under contact noise, not detection of membership change. "Random beat the profile at 16%"
must be read that way: with no movers, the profile ranks nodes whose neighbour-class mix
shifted by chance, and spreading updates at random does at least as well. It is not
evidence that the profile misses real movers. A real network with genuine membership change
(or planted moves on a real backbone) is needed to test that.

## 2026-12-23 — Reliability audit of the near-perfect selection recall

The CSV arithmetic was independently checked against the archived task 10 run.
All 16 score-bench rows give integer hit counts that agree with their precision,
recall, target slots and reference mover counts. Eq. 14 matches the archived
in-run counts exactly. At t1 the profile found 4,014/4,022 movers (99.801% recall)
and selected 712 other nodes (84.934% precision). At t2 it found 3,867/3,871
(99.897% recall) and selected 774 other nodes (83.323% precision). The archive
contains neither the raw graphs nor the individual score rankings, so these
checks do not independently reproduce the 30K profile scores or AP.

The score-bench code uses only the previous frame's inferred centre partition
and the two aligned adjacency matrices for the profile. The separate
`profile_truth` row uses reference memberships. A regression test independently
recomputes the score with explicit neighbour counts and SciPy's Jensen–Shannon
distance squared. It also changes reference labels and the future graph while
holding the two input graphs fixed and checks that the original profile scores
are identical. This tests score-level information flow. The full benchmark
loader still uses the community files to identify isolated members and construct
a common node index. A strict edge-only input sensitivity analysis remains open.

**Audit protocol.** Before interpreting the full pilot, independently verify the
raw timeline covers each community line once, flag overlapping memberships,
match reference mover counts, verify the dataset hash, recompute NMI from the
saved predictions, and reproduce profile ranking hits from the two graphs and
the previous prediction. Use the same eligible nodes and budget. Report any
count differences, including numerical ties at the budget boundary.
Compare recall and AP against lowest degree, absolute degree change, random
and a profile using a shuffled previous predicted partition (seed fixed by run
seed and transition). This addresses the negative degree correlation observed
in the score bench. If any simple control matches the profile, investigate the
generator's degree or membership structure before claiming that neighbour
communities explain the gain. Use the same controls on subsequent held-out
data. The audit is exploratory and the two original transitions remain a
development result. Report recall and clustering NMI as separate metrics. The
0.94 edge churn statistic is symmetric-difference divided by union and should
be labelled accordingly.

`scripts/cluster/audit_profile.py` performs the audit on the completed causal run
on CPU. `score_diagnostic.py --audit` independently checks the original profile
score vector and adds the degree and shuffled-partition controls on a rerun of
the score test bench. No additional 30K audit results have been obtained yet.

## 2026-12-23 — Task 230 result: the causal profile holds NMI near full updating at 16%

**Run.** Task 230 (`ours_causal_profile`), run `8d5b4fdfd43249e48be86f00434d5b9a`, Birth-30K
dataset 1, algorithm seed 101, ten snapshots. [Per-snapshot rows](../reports/bd30k_causal_profile_seed1.csv),
transcribed from the TC1 terminal; the manifest and the audit output are still to be copied.

**Consistency checks (protocol of 23 Dec).** Ten snapshots; t0 NMI 0.997868, identical to
task 10; `available_at = t` at every step; selected slots (4,726 … 4,059) and updated rows
(4,726, 4,812, 4,824, 4,753, 4,785, 4,674, 4,604, 4,553, 4,492) identical to task 10 at
every transition. The dataset hash is not yet checked (manifest not copied).

| Mean NMI, t1–t9 | NMI at t9 | Mover recall, t1–t9 |
| --- | --- | --- |
| Task 10, Eq. 14 lookahead: 0.537882 | 0.344050 | 0.19–0.25 |
| **Task 230, causal profile: 0.990851** | **0.988214** | **0.9986–1.0000** |
| Task 180, full update: 0.995666 | 0.989983 | (all updated) |

**Against the pre-registered rule.** Promising (mean ≥ 0.766774 and t9 ≥ 0.667017): met.
Near full updating (each within 0.02 of task 180): met, gaps 0.0048 (mean) and 0.0018 (t9).
At most 5 movers were missed at any transition. The profile's t−1 labels here are the
method's own predictions, so the feedback loop held for nine transitions.

**Other observations.**
- Raw landmark coordinate cosine is 0.28–0.50 (0.36–0.61 after column matching), far lower
  than task 10's, yet NMI stays near 0.99. With correct selection, landmark axis drift does
  not damage the read-out over ten snapshots on this sequence; H2 is not needed to explain
  the collapse.
- Scoring takes 0.6–0.7 s per snapshot (Eq. 14: about 4.6 min), but the summed phase times
  are about the same as task 10's (93.8 vs 89.5 min): landmark and clustering phases
  dominate. No runtime claim follows from this run.

**Scope.** One dataset and seed, already inspected; selection on a benchmark whose
generator redraws edges from current memberships, which favours neighbour-profile scores.
The follow-up in the protocol applies: a fixed-protocol comparison on separate sequences
(datasets 2–5) with causal Eq. 14 and random at equal budgets, plus a real graph with genuine
membership change.

## 2026-12-23 — Draft fixed protocol for Birth-30K confirmation on datasets 2–5

**Status.** Protocol drafted before examining the profile score-bench outputs or
full causal runs on datasets 2–5. Requires Arshad's approval before publication
or job submission. This follows the completed dataset 1 development pilot and its
reliability audit protocol. The configuration and all decision rules below are
to be fixed before the confirmation starts.

**Development evidence.** Recalculation from `reports/bd30k_causal_profile_seed1.csv`
and the archived task 10 CSV gives mean transition NMI 0.990851 versus 0.537882,
final NMI 0.988214 versus 0.344050, and identical 42,223 recomputed embedding rows
over t1–t9. The profile selected 32,739 of 32,755 observed movers across those
transitions. The full-update reference has mean transition NMI 0.995666 and final
NMI 0.989983. The task 230 manifest and independent raw-data audit are still pending.

### Research question and scope

Can the causal community profile preserve clustering quality at the published
16% selected-node budget on several independently generated Birth-30K sequences,
and improve on other label-free causal selectors using the same factorisation?
Can it retain most of the quality of full updating? Dataset 1 is development data.
Use **all of dataset seeds 2, 3, 4 and 5**, with algorithm seed **101**. The earlier
lookahead baselines on these graphs have been inspected. They are held out from
the development of the full causal-profile pilot. They come from the same
generator and cannot establish generalisation to a different graph family.

### Runs and pairing

Use all ten snapshots, t0–t9, with the same graph files, active-node handling,
elbow k, corrected factorisation settings and optimiser as task 230. Freeze
`OURS` from `scripts/cluster/repro_deviations.py`, including r = 80, PMI window 2,
landmark fraction 0.5, λ = 0.2, β = 20, s = 50, 100 iterations, fresh centre
distances, retained promoted landmarks, random landmark initialisation, native
k-means, float32 and CuPy lean memory. Use per-phase RNG and the same algorithm
seed within each graph. Fixed μ = 0.16 for all three causal selectors, with
mandatory arrivals and returns in addition. Use each method's previous outputs
as its state. The profile uses only its own preceding predicted partition and
the two observed graphs. Reference labels are evaluation-only.

| Dataset | Archived lookahead Eq. 14 | Causal profile | Causal Eq. 14 | Causal random | Full update |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2 | 12 | 232 | 242 | 252 | 182 |
| 3 | 14 | 234 | 244 | 254 | 184 |
| 4 | 16 | 236 | 246 | 256 | 186 |
| 5 | 18 | 238 | 248 | 258 | 188 |

- Profile (existing `ours_causal_profile`) is the primary method.
- Append `ours_causal_eq14` with `OURS` parameters and the causal runner. Its
  Eq. 14 score uses only t−1 and t. Append `ours_causal_random` with `OURS` and
  `scorer: random`, also with the causal runner. The proposed task IDs above
  assume these two variants are appended in that order at positions 24 and 25.
  Verify task IDs and resolved configurations before submission. Earlier task
  IDs and method defaults must remain intact.
- `ours_mu1` is the existing full-update quality reference, with μ = 1 and the
  lookahead runner, as in the development pilot. Every active node must actually
  be updated. With all nodes selected, the ranking cannot affect the choice of
  updated rows. Its output availability and timings are recorded as lookahead.
- Use the archived corrected lookahead Eq. 14 results as a historical paired
  comparison, conditional on dataset and configuration checks below. These runs
  record earlier commits and dirty worktrees. The new causal comparisons use a
  single code revision and are the primary comparisons. A fresh lookahead rerun
  is needed if the archived comparison cannot be verified or if a same-revision
  lookahead comparison is needed for a stronger claim.

This is 16 new full runs, about 28–40 GPU-hours at the earlier 1¾–2½ hours per run,
plus the score-only checks, audits and queue time. One algorithm seed per graph
is the fixed confirmation design. Do not choose between seeds after viewing
results. Algorithm seed 102 is a possible separately specified robustness check
if time permits, using all four graphs and all policies. The graph sequence is
the statistical unit for the main analysis.

### Integrity and reliability checks

1. Obtain the task 230 manifest and independent CPU audit before interpreting
   the pilot as a verified paired result. The dataset hash must match the
   archived task 10 manifest; its method settings and seed must match the
   protocol. Independently recompute NMI, mover counts, selected hits and
   simpler control scores. Resolve overlapping reference memberships, dataset
   mismatches or unexplained ranking discrepancies before using affected
   evidence in a confirmation claim.
2. Record the exact new commit, tracked worktree status, dependency versions,
   dataset hash, GPU, dtype, seed and resolved method parameters for each run.
   Keep algorithm source and experiment configurations fixed across the new
   runs. Untracked logs may cause `code_dirty: true`; preserve the status output
   and investigate tracked changes. Match the archived dataset hashes below.
3. Check exactly ten finite NMI rows in time order. All three causal methods
   must have `available_at = t`, identical t0 settings, and t0 NMI within 0.001
   of the corresponding archived lookahead baseline and the new full reference.
   Check that their active nodes, mandatory rows, selected slots and total
   updated rows agree at every transition. Each policy starts with all nodes
   updated. The full reference must update every active node at every snapshot.
   Record deviations and investigate them. A comparison at different realised
   work cannot support the equal-budget conclusion.
4. For each new profile run, run `audit_profile.py` on its saved predictions and
   raw data. Require matching raw timeline and labelled mover counts, dataset
   hash, recomputed NMI and profile hits. Record differences attributable to
   numerical ties explicitly. Preserve the audit CSV and the underlying run
   artefacts. The audit must include the lowest-degree, highest-degree, absolute
   degree-change, random and shuffled-past-partition controls. The profile's
   nearest-centre score-only results on t1–t2 are supplementary diagnostics.
   Where those jobs have already been submitted without `--audit`, retain their
   output and use the independent CPU audit of the full runs for these controls.
5. Record the presence of labelled isolated nodes and the existing loader's
   reference-derived active-node/remapping choices. If stronger online claims
   depend on an edge-only input, test that sensitivity separately on dataset 2,
   fixed in advance, using the same policies and raw edge-endpoint node sets.
   Reference labels would be joined only for evaluation on observed nodes.
   Keep this distinct from the matched benchmark confirmation.

The archived lookahead seed-101 runs have these dataset identities (source:
`~/Downloads/round4_results.tar.gz`, original manifests).

| Dataset | SHA-256 dataset hash |
| --- | --- |
| 2 | `6314af7fb07294b1a308191e585f7523c8ab8c61d0ae11910e2313f6c2a00f2d` |
| 3 | `e242dd2257f321cad9c49f3ad2ba536ffe3626f84652309c5fb7d19bed480b7f` |
| 4 | `2d3271409da996fd3bdbed029df33143c2208b440ddfe836370e52363fd530fb` |
| 5 | `12ab467cc07755b56dab35ce01de2395297a5866c75cf1363a58a1900edd36eb` |

### Outcomes and decision rules

For each run compute mean NMI over t1–t9, weighting transitions equally, and NMI
at t9. Report t0 separately. The primary effect is the paired difference in mean
transition NMI between the profile and each of causal Eq. 14 and causal random
on each of the four graphs. Also report ARI, NF1, mover precision and recall,
average precision from the independent score audit, missed-budget and missed-
ranking counts, updated rows (including mandatory), updated fraction, and output
availability. Show each graph's results and the mean and range of the four paired
effects. Nine transitions on the same graph are correlated. With four graph
seeds, report descriptive consistency and effect size, without a claim of
statistical significance or a population-level confidence guarantee.

- **Primary selection improvement.** Require the profile's mean transition NMI
  to exceed both causal controls on each of the four graphs, and the average of
  the four paired differences to be at least +0.02 NMI against each control.
  Report the actual paired differences and any failure of this criterion.
- **Near full updating.** On each graph, mean transition NMI and t9 NMI must
  each be at least the corresponding full-update value minus 0.02. Report
  how many of the four graphs meet both criteria, the largest quality loss,
  and the actual work reduction versus full updating. Describe the result as
  consistently near full updating only if all four graphs meet both criteria.
- **Earlier lookahead gap.** Where the archived pairing is verified, compute
  the fraction of the historical gap between Eq. 14 and full updating closed
  by the profile, for the mean and final NMI separately. Apply the development
  pilot's half-gap threshold to both quantities on each graph with a positive
  gap. A non-positive full-minus-baseline gap gives no defined fraction.
- **Selection mechanism.** Report mover recall and AP for the profile and the
  simpler audit controls for each graph. Average over transitions with known
  movers, then over the four graphs. Treat a control scoring at least the profile
  minus 0.05 on either averaged recall or AP as reason for further investigation of the
  degree or generator confound. The full causal control runs establish the
  clustering effect; the score-only controls test its possible mechanism.
  Compare the scores even if the NMI threshold is missed. Any improved selector
  motivated by these results requires a new development and evaluation split.
- **Computation.** Report actual recomputed-row counts and summed phase times.
  Where available, record matched end-to-end run times on the same GPU as a
  secondary descriptive result. Lookahead frame precomputation shifts some
  landmark work into its scoring timer, so its individual score timing is not
  a like-for-like cost measure. A causal output becomes available at t; the
  lookahead output may wait for t+1. No speedup claim is specified by this
  confirmation protocol.

### Execution and stopping

Prepare and test the two new causal variants and a separate 16-task order file
before submission. Plan to run profile, causal Eq. 14, random, full update for
dataset 2, then the same four policies for datasets 3, 4 and 5. Use the existing
single self-chaining runner once the score-only job is finished and its two
submission slots are available. Do not use score-bench outcomes to select which
of the four datasets receive full runs. Keep the method and budget fixed.
Record any failed or incomplete run with its cause. Retry technical failures
under the same scientific configuration and preserve all successful runs.
If a scientific configuration change becomes necessary, record the revised
protocol and treat the affected results as development evidence. Report any
incomplete matrix transparently if the time budget is exhausted. Stop after
the sixteen runs and audits to assess the fixed criteria before expanding to
other budgets, graph families or adaptive thresholds. Tasks 210/220 and Stage B
remain on hold. A real graph with membership change and a harder synthetic
change/noise regime are separate subsequent evaluation questions.

## 2026-12-23 — Draft E8b protocol: planted membership changes on a high-school contact backbone

**Question.** Does the causal community-profile selector retain its advantage when
changes occur gradually in a graph with a persistent, heterogeneous contact topology?
Birth-30K has very high edge churn. The actual high-school sequence has fixed class
labels, so it supplies a stability test and no reference movers. The semi-synthetic
study provides known movers and controls how their contacts evolve. Its starting
network is real; all later membership changes and contacts altered by the generator
are simulated. The original observed-school results remain separate.

**Backbone, chosen before any semi-synthetic method runs.** Use the first complete
observed local day (zero-based daily snapshot 1) from the same SocioPatterns 2013
high-school source and loader as the 16 December study. The source archive has
SHA-256 `ecf4a90312c8d72057f72e936c366b470e63876da7db846300044795f045e2ea`.
The selected day has 310 active students, 2,573 distinct undirected edges, nine
classes, mean degree 16.60, and 2,036/2,573 edges within classes (0.7913).
The hash of an initial snapshot reindexed to t0 with its class reference labels is
`ae20185dde48e38b409fc47be68d6bfd1b02e8d0709076d310af0b0b2cc14fdf`, using
`runner.manifest.dataset_hash` and an empty event list. All ten synthetic snapshots
will have the same 310 raw student IDs. The observed school days have edge churn
0.71–0.75; simply using those daily graphs and imposing new labels would leave high
uncontrolled churn and potentially inconsistent labels. Begin from this one real
graph and evolve it cumulatively. Synthetic step numbers do not represent observed
calendar days. The dataset source and study are cited in the 16 December protocol;
the proposed alternative benchmark designs are in `docs/real_network_options.md`.

### Generation rule, fixed before implementation

Generate t0–t9. At t0 keep the original graph and class reference. For each transition,
copy the previous graph and previous reference memberships. Use independent random
streams derived from (graph seed, transition, phase) for background swaps, movers,
and membership-related swaps. Sample from sorted node and edge lists to make the
generator reproducible. The streams must be independent of selection-method seeds,
scores and results. No synthetic graph will depend on a clustering method's output.

1. **Background contact change.** Let b be the nominal fraction of edges to
   replace through background swaps. Request `floor(b × |E| / 2 + 0.5)` successful
   double-edge swaps. Choose two disjoint existing edges uniformly at random and
   randomly choose a cross-pairing of their endpoints. Accept a swap when it creates
   neither a self-loop nor an already present edge. This noise is independent of
   community labels. Allow up to 100 attempts per requested success, stopping the
   phase at the requested count or the total attempt limit. Record the realised count.
2. **Membership change.** Let f be the nominal fraction of movers. Choose
   `2 × floor(f × n / 2 + 0.5)` distinct students in pairs from different current
   reference classes. For each pair, sample the first remaining student uniformly
   and the second uniformly from remaining students with a different current class.
   Exchange their class memberships. This keeps the population, nine classes and
   class sizes fixed. Movers are chosen without degree-based weighting. Membership
   changes persist into the next step, and a student may move again in later steps.
   The proposed 5%, 10% and 15% conditions give 16, 32 and 46 movers respectively
   on 310 nodes, all within 50 selected slots at μ = 0.16. Verify counts exactly.
3. **Partial contact adjustment.** Let a be the fraction of each mover's degree
   requested as contact swaps. Process the movers in a seeded random order. For
   each mover u, request `floor(a × degree(u) + 0.5)` successful swaps. Sample
   an edge (u,v) where v is a non-mover outside u's new class. Sample a non-mover x
   in u's new class, then an existing neighbour y of x who is also a non-mover.
   With four distinct endpoints, replace (u,v) and (x,y) by (u,x) and (v,y) if both
   new edges are absent. From the moving node's perspective this replaces one
   outside-class contact by a within-class contact. Both swaps preserve every
   endpoint's degree. Restricting the other three endpoints to non-movers prevents
   interference with another mover's requested edge count. The partner edge swap
   necessarily affects some non-movers' contacts too. If no feasible candidate
   exists or the attempt limit of 100 times the requested count is reached, retain
   the graph and record the shortfall. Do not add arbitrary edges to force the
   target. Remaining edges persist. A partial adjustment may leave ambiguous
   memberships. Retain these cases and measure the full-update reference quality.

This rule preserves each student's degree and the total number of edges at every
step. It provides a direct check on the possible degree confound from Birth-30K.
It also creates observable membership changes through local rewiring, which can
favour simple edge-change scores. The amount of evidence for the planted change
is deliberately varied. The generator records every exchange pair, successful
swap count, requested swap count, realised edge churn, per-node degree and within-
class edge share. For each mover, report the share of neighbours in the destination
class before and after the transition, and the share whose new class contains the
largest number of their neighbours. These are diagnostics of the strength of the
planted signal, not inputs to the selector.

### Fixed experiment matrix

| Condition | Nominal movers f | Mover contact swaps a | Background edge replacement b |
| --- | ---: | ---: | ---: |
| Few moves | 0.05 | 0.50 | 0.04 |
| **Primary moderate moves** | **0.10** | **0.50** | **0.04** |
| Many moves | 0.15 | 0.50 | 0.04 |
| Weak membership signal | 0.10 | 0.25 | 0.04 |
| Strong background noise | 0.10 | 0.50 | 0.20 |
| Stability control | 0.00 | 0.00 | 0.20 |

Report realised churn as the symmetric edge difference divided by edge union.
The nominal b is a swap-count target, not a measurement of churn; repeated swaps
can affect the same edges. A seed or condition will not be regenerated because of
its realised mixing, full-update NMI or any method's scores. Use development graph
seeds 601–603 for generator invariants, reproducibility and runner smoke tests.
Use graph seeds 701–705 for the fixed evaluation. The same five seeds occur in all
six conditions; the paired substreams make the movement choices comparable
between conditions with equal f. These are five independent perturbation schedules
conditional on the same school backbone, not five schools. Algorithm seed 101
for all methods. Any method improvement based on these five test seeds requires
new held-out perturbation schedules and preferably an additional real backbone.

Compare four methods using the real-pilot settings in `configs/e8_highschool.yaml`
(elbow k, k range 2–20, r = 20, PMI window 2, 100 iterations, λ = 0.2, β = 20,
landmark fraction 0.5, retained promoted landmarks and fresh centre distances).
Use NumPy float64 on CPU with one thread and the existing per-phase RNG scheme.
Freeze the same factorisation and read-out settings for all four. Each method
receives only `GraphSnapshot` nodes and edges, and its previous state. Reference
memberships and move records belong to `EvalAnnotations` and evaluation files.

| Method | Score | Selected budget after t0 |
| --- | --- | ---: |
| Causal profile | Community profile on its own previous predicted labels | 16% |
| Causal Eq. 14 | Eq. 14 with the future terms removed | 16% |
| Causal random | Seeded random | 16% |
| Causal full update | Same profile configuration | 100% |

All policies update all 310 students at t0. In the fixed-node sequence all three
selective policies must update exactly 50 nodes per transition and full updating
must update all 310. Check equal realised work and `available_at = t` before a
paired comparison. The matrix comprises **120 CPU runs** (6 conditions × 5 graph
seeds × 4 policies). Measure the development smoke-run wall time to estimate the
local execution time before launching the evaluation. GPU time is unnecessary.

### Measurements and decisions

For every snapshot report NMI, ARI, NF1, modularity, updated rows, selected slots,
mover precision and recall, missed-budget and missed-ranking counts, and phase
timings. Report actual edge churn, class mixing, movement counts and realised
swaps for the generated data. Evaluate clustering against the planted current
membership labels. Use the independent edge-count Jensen–Shannon calculation to
check profile scores and selected hits from the saved past predictions. As cheap
selection diagnostics, also rank by unnormalised neighbour-set symmetric
difference, neighbourhood Jaccard distance, degree and degree change, random,
and profile with shuffled past predicted labels. Use the same eligible nodes and
50-slot budget for each. No additional full runs are implied by these score probes.

Primary summary is mean transition NMI (t1–t9) on the moderate-moves condition,
with t9 NMI as the sustained-quality outcome. Compute paired differences within
each of the five graph seeds for profile versus causal Eq. 14 and random.
Pre-specify a meaningful selection gain as average paired NMI difference at least
+0.02 against each control and a positive difference against each on all five
sequences. Use the same 0.02 quality-loss tolerance as Birth-30K for the profile
relative to full updating, for both transition mean and t9 NMI on each sequence.
Report absolute NMI and all paired deltas and the count of sequences meeting these
criteria. A low full-update NMI indicates the planted labels can be difficult
to recover with this factorisation even when every row is refreshed. The full
reference is a comparison point, and a selective run can outperform it.

Report the other four movement conditions separately by the same metrics and
decision thresholds; do not combine them into the primary test or select the
condition that favours the method. Compare mover recall and AP against the simple
score controls and investigate any control scoring within 0.05 of the profile or
better on either average. On the stability control with no movers, recall and AP
are undefined. Report class agreement and stability over time; fixed-budget
selection still updates 50 nodes even without membership movement. Compare the
stability outcome with the real observed school pilot in its own context.

Average transitions first, and then average the five paired sequence summaries.
Report ranges and per-seed effects. All schedules share the one real starting
graph; avoid a conclusion about the general population of real networks or
claims of statistical significance from the five schedules. Timings are local
CPU descriptions and do not establish paper-scale speedups. This protocol plants
individual membership exchange only, with fixed community counts and sizes.
Birth, death, merge and split tracking require a separate event-evaluation
protocol. A weak result in one or more conditions is reportable evidence of
where the causal score helps or fails.

### Verification and stopping

Before scientific runs, implement the generator as an explicit opt-in data source
or equivalent reproducible driver. Verify stable IDs, class sizes, exact mover
counts, symmetric simple edges, all degrees unchanged, independence from method
predictions, and deterministic replay by graph seed. Store generated sequences,
reference and generation settings separately from method inputs. Record the
backbone and dataset hashes in run manifests, and verify paired methods share
the same synthetic graph hash. Run causal contract tests and confirm the t0
predictions match across the four policies. Audit independent profile scores and
NMI from saved predictions. Run the frozen six-condition matrix, retaining failures
and retrying technical errors with the same configuration. Stop after this matrix
and report both improvements and failures. This work can proceed locally while
the Birth-30K confirmation runs on TC1. The protocol is drafted only; no scientific
semi-synthetic runs have started.
