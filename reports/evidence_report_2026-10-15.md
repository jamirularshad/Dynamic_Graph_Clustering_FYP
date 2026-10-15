# Evidence report, 15 Oct 2026: corrected claims, provenance and the oracle/causal k diagnostic

**Scope of this report.** It covers Parts 1 and 2 of the revised phase: freezing and correcting the evidence, and the bounded diagnostic. Part 3's protocol is a **draft for approval** (§5), not yet frozen or run. Parts 4 and 5 have not started; §6 lists what already exists.

**Code state.** Branch `week4-adaptive-budget`:

- `743a44a` freezes Weeks 4 and 4b;
- `cd0d1ee` fixes the verdicts and records provenance;
- `da07653` adds the diagnostic protocol and script, committed before any run;
- `045caae` records the diagnostic results;
- `d9adbc5` adds the provenance inventory.

All 115 tests pass, and ruff and pyright are clean. Nothing has been pushed.

---

## 1. Corrected claims

| Claim as previously stated | Corrected statement |
|---|---|
| Confirmation primary (absolute vs fixed 6%, elbow k, seeds 301–320): "saves work" | **Superiority not shown.** Δ NMI −0.0016 [−0.0037, +0.0005], recomputed-row ratio 0.94. The protocol declared superiority with no work tolerance; the script had applied the Week 4b combined rule. This is not evidence of equivalence: the interval allows up to 0.0037 NMI loss. |
| Absolute "matches fixed 10% with 22% fewer updates" (Week 4b, oracle k) | It held on the Week 4b test (−0.002 [−0.004, −0.001], ratio 0.78). It **did not replicate** in the confirmation (−0.0044 [−0.0065, −0.0023], ratio 0.77): non-inferiority within 0.005 is inconclusive. |
| "Timing is what matters" (+0.048 over the random-timing replay) | This shows that the absolute rule's *uneven* schedule must be placed at the right times. It is **not** a comparison with even updating. Against even updating at about the same work (fixed 6%), superiority is not shown. |
| "Saves work" | Every work figure so far is **recomputed node rows**, not runtime (see §4.4). |
| Fixed 6% as "the" fixed comparator | Fixed 6% was the **validation-selected** comparator. It is not the best fixed policy overall: only 4–7% and 10% were tested in the confirmation. |

The verdict logic now lives in `src/dgc/metrics/verdicts.py`. It takes an explicit criterion per comparison (superiority, non-inferiority, the Week 4b combined rule, or descriptive). `tests/test_verdicts.py` is a regression test for the mislabelled primary. Regenerating the Week 4b tables changed nothing except an added `criterion` column, which I checked.

---

## 2. Provenance (`reports/provenance.csv`, generated from run manifests)

| RNG scheme | Status | Experiments | Runs |
|---|---|---|---|
| shared generator (before Week 4b) | **rerun before reporting** | 39 | 116 |
| per-phase-v1 | validation | 24 | 240 |
| per-phase-v1 | valid, inspected test (Week 4b, seeds 201–220) | 10 | 200 |
| per-phase-v1 | confirmation test, now inspected (seeds 301–320) | 8 | 160 |
| per-phase-v1 | exploratory, 3 seeds (rerun E4/E5 grid) | 36 | 108 |
| per-phase-v1 | diagnostic (this report) | 6 | 300 |

- **Needing reruns before they can be reported:** E0 smoke, E1 reproduction (10 Oct), and the E2/E3 pilots and estimator selection (12 Oct). This includes the Week 3 headline numbers (0.991 vs 0.886 vs 0.879), which predate the RNG correction.
- **Code identity of the Week 4/4b runs:** their manifests record the Week 3 commit with uncommitted changes. Rerunning three saved runs at `743a44a` (the confirmation absolute and fixed 6% runs on seed 301, and the Week 4b fixed 5% run on seed 201) reproduced every non-timing column exactly. So those results are attributable to `743a44a`.
- **New manifests** record `worktree_sha256` (a hash of any uncommitted changes) and `rng_scheme`, alongside the commit, configuration, seeds, k mode, package versions and hardware they already recorded.

---

## 3. Diagnostic: why the positive result weakened

**Question.** Why did +0.027 (absolute vs fixed 5%, oracle k, seeds 201–220) become a tie with fixed 6% (elbow k, seeds 301–320)? Three explanations were possible: the budget, the community-count mode, or the sequences.

**Design (fixed before running).**

- A full factorial on identical sequences, paired by seed: {fixed 5%, fixed 6%, absolute} × {oracle k, elbow k} × seeds 101–110, 201–220 and 301–320. That is 300 runs, with per-phase random streams.
- τ = 0.1087, which is identical under both k modes.
- Every seed set had been inspected before, so this is diagnosis only. Oracle k is diagnostic only.

**Results** (paired Δ NMI [95% CI] over 50 sequences; per-seed-set values are in `reports/diag_kmode_contrasts.csv`):

| Contrast | oracle k | elbow k | Row ratio |
|---|---|---|---|
| fixed 6% vs fixed 5% | +0.024 [+0.021, +0.026] | +0.024 [+0.021, +0.026] | 1.06 |
| absolute vs fixed 5% | +0.023 [+0.021, +0.026] | +0.023 [+0.020, +0.025] | 1.00 |
| absolute vs fixed 6% | −0.001 [−0.002, +0.001] | −0.001 [−0.002, −0.000] | 0.94 |
| elbow vs oracle k (absolute) | — | −0.001 [−0.002, −0.000] | 1.00 |

**Per seed set, absolute vs fixed 5% / absolute vs fixed 6%:**

| Seed set | oracle k | elbow k |
|---|---|---|
| 101–110 | +0.021 / −0.003 | +0.021 / −0.003 |
| 201–220 | +0.027 / +0.001 | +0.026 / +0.000 |
| 301–320 | +0.021 / −0.001 | +0.020 / −0.002 |

**Diagnosis.**

1. **It is the comparator budget.** The gain over fixed 5% reproduces in every seed set and under both k modes. The tie with fixed 6% also holds everywhere. The result weakened because the confirmation protocol chose 6%, not because of causal k or the sequences.
2. **Causal k costs little in this setting.** The elbow estimate is off by one (9 or 11) on 3% of snapshots, and costs at most 0.002 NMI.
3. **Sequence variation is small.** Each contrast's seed-set means agree within their intervals.
4. **The mechanism is in the generator.** Every burst step moves exactly 24 nodes (6% of 400), and quiet steps move none.

| Policy | Selected per burst step | Selected per quiet step | Recall of moved nodes on burst steps | Landmark-only rows per step |
|---|---|---|---|---|
| fixed 5% | 20 | 20 | 0.83 | 36–48 |
| fixed 6% | 24 | 24 | 0.995 | 36–48 |
| absolute | 46 | 8 | 0.999 | 38–45 |

A fixed budget sized to the peak demand therefore matches the adaptive rule. Adaptivity only saves quiet-period selections, and that saving shrinks to about 6% of recomputed rows because landmark work does not depend on the budget.

**What this means for the hypothesis.** On this generator, the adaptive rule's advantage over a well-tuned fixed budget is close to zero by construction. The open question is whether adaptivity helps when demand varies in *size* as well as timing, so that no single fixed μ fits every burst. That setting is suggested by this diagnostic, so it must be pre-registered and tested on fresh seeds (§5). A null result there would be a legitimate finding.

---

## 4. Early profiling hint (not a result)

From the diagnostic runs' per-phase timings. These were measured with 8 concurrent jobs on 10 cores, so the runs competed for CPU.

1. **Shared work dominates method time.** Landmark computation (PPMI, k estimation, centres, landmark selection) takes 52%, factorisation 44%, scoring and thresholding 1%, and k-means read-out 2%.
2. **The adaptive rule was slower, not faster.** Its median paired wall time was 1.16× fixed 6% (IQR 1.05–1.24), although it recomputed 6% fewer rows. Factorisation time per quiet step was 0.287 s against 0.263 s, even though it selected 8 nodes instead of 24.
3. **Run order and contention may explain this.** In each k mode, the absolute runs were queued last. This finding can't be relied on until timing is measured under controlled concurrency (Part 4).
4. **"Fewer rows" must not be described as "less runtime"** until that measurement exists.

---

## 5. Draft protocol for Part 3 (for approval; nothing run)

**Hypothesis.** At comparable cost, causal adaptive budgeting gives meaningfully higher quality than a validation-tuned fixed budget, *or* lower cost within a 0.005 NMI loss. It is expected to help, if at all, where change demand varies over time and in size.

**Regimes.** All have 50 snapshots, 10 × 40 nodes, a fixed population, edge persistence 0.9 unless stated, and elbow k.

| Regime | Definition | Role |
|---|---|---|
| quiet | no membership change | false-spend check |
| gradual | 2% of nodes moved every step | constant demand |
| bursty-constant | the current mixed generator (bursts of 6%) | replicates the diagnostic setting |
| bursty-variable | burst fraction drawn per burst from {2, 4, 6, 8, 10, 12}% | variable demand. **Post-hoc motivation, stated as such.** |
| noise only | every edge redrawn (persistence 0), no membership change | τ-transfer and false-spend check |
| harder (one setting) | bursty-variable with the mixing ratio doubled from 0.2 to 0.4 at the same expected degree (p_in 0.187, p_out 0.0136) | not near the quality ceiling |

The harder setting is fixed by a standard difficulty step (mixing ratio) before any method is run. It is not searched.

**Policies.**

- Fixed μ ∈ {2, 3, 4, 5, 6, 8, 10, 16}% (16% for context), plus full updating.
- Absolute (α = 0.01), with τ calibrated on quiet validation sequences of the same noise level. τ's noise-level dependence is a stated assumption; warm-up calibration is Week 5's item.

**Seeds.** Validation 401–410; fresh test 501–530 (n = 30). All are paired, with per-phase random streams.

**Comparators, chosen on validation per regime and frozen before test:**

- **Cost-matched:** the smallest grid μ whose validation recomputed rows are at least the adaptive rule's. Criterion: superiority (CI above 0, row ratio ≤ 1).
- **Quality-matched:** the smallest grid μ whose validation NMI is at least the adaptive rule's. Criterion: non-inferiority within 0.005. A saving counts as *meaningful* only if the row ratio is ≤ 0.90 **and** the runtime ratio is ≤ 0.90.
- Every fixed point is shown on the curves. The validation-selected comparators are marked separately from the best fixed point in hindsight on test.

**Metrics.** NMI and ARI overall and in change windows (change steps plus 2), recomputed rows, and end-to-end method runtime (scoring, thresholding, landmarks, factorisation, read-out; refresh is not applicable until Week 6). Uncertainty is a paired t-interval over sequences, never over snapshots.

**Runtime method.** Quality runs use 8 parallel jobs. Runtime is measured in a separate pass: 10 test seeds per regime, one job at a time, BLAS pinned to 1 thread, policy order randomised per seed. Hardware is recorded in the manifests.

**Cost.** Six settings × 10 policies × 40 seeds is 2,400 runs, about 2.5 h at 8 jobs, plus the serial timing pass (about 600 runs, about 4–5 h).

**Generator change needed.** A variable burst fraction. It draws from its own random stream, so existing datasets stay byte-identical; I'll verify that against the saved dataset hashes.

---

## 6. Parts 4 and 5: starting points (not started)

- **Profiling (Part 4):** phase timings are already logged per step. What's still needed: a controlled serial pass, per-node cost against degree, and whether factorisation time scales with the number of free rows at all (the §4 hint suggests it might not).
- **Event tracker (Part 5):** the overlap-graph tracker (`dgc/tracking/tracker.py`) and event matching with precision, recall, false events and delay (`dgc/metrics/events.py`) already run in every experiment. The next step is per-policy event tables from the existing outputs, plus a noise-only false-event check.
- **Real data:** only the DyG-MF Birth-Death benchmark loader exists. SocioPatterns is not yet loaded, and I have not yet audited which of its labels or events are genuine.

---

## 7. Recommendation and risks

**Recommendation.** Approve or amend §5, then run Part 3 together with the Part 4 controlled timing pass. Start Part 5's event tables from existing outputs alongside.

**Risks.**

1. **Generator dependence.** Adaptive benefit may exist only in synthetic demand patterns we design. Real-data evidence (E8) is the guard.
2. **Shared work.** Landmark work dominates rows (and possibly runtime), so a node budget may not translate into compute savings at all. Part 4 may redirect the contribution toward landmark policy or refresh.
3. **τ is noise-level specific.** Warm-up calibration is unproven.
4. **The planted graphs are easy.** The one harder setting is limited coverage.
5. **The Week 3 results need rerunning** under the corrected random streams before thesis use.

**Checkpoint.** If tuned fixed budgets remain competitive in §5, the negative result is documented and a revised central contribution goes to the supervisor. I won't change the thesis direction without that discussion.
