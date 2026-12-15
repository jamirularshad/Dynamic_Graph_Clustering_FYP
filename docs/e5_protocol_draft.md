# E5 protocol: cost-aware selection (DRAFT, 2026-12-15, not yet fixed)

**Status.** Draft for the user and the supervisor. Nothing here has run. Sections marked **[decide]** need a decision before the protocol is fixed in the design log. Builds on the timeline report (E5 section) and the design log's "Week 5 plan" (2026-10-13).

## Question (RQ3)

At a given real computational cost, does choosing which nodes to update by **expected benefit per unit cost** give better clustering than:
- updating everything;
- a fixed fraction;
- an adaptive node count (the absolute rule);
- ranking by score alone, or choosing at random, under the same estimated cost?

Equivalently: does it reach the same quality at lower runtime?

## Stage 0: prerequisite (running now)

The landmark-fix recheck (design log, 2026-12-15) decides the **landmark policy E5 is built on**. If the fix removes most landmark-only work, E5 uses `promoted_landmarks: keep`, and the October "budget-independent landmark cost" no longer dominates the work.

## Stage 1: profiling, and the gate that decides E5's form

Cost-aware ranking only helps if nodes **differ in cost**. In our dense implementation, re-estimating one more dynamic row adds work proportional to the number of rows, not to any node's degree. The landmark step computes full products whatever is selected. **Prediction from the code:** time per step ≈ a fixed cost + a cost per updated row that is the same for every row (with separate fixed costs for PMI, centres, elbow and landmarks).

**Profiling runs** (quiet machine, one thread, `promoted_landmarks` from Stage 0):
- `e4b_mixed` sequences at 400 nodes (fitting), plus 800 and 1,600 nodes (held out).
- Budgets swept from 5% to 100% to vary the number of updated rows.

**Cost models fitted to per-step factorisation time:**
- (a) uniform: c0 + c1 × rows;
- (b) (a) + c2 × sum of the updated nodes' degrees;
- (c) implementation-derived: separate terms for landmark rows, non-landmark rows and Ψ columns.

**Gate G1 [decide the threshold]:**
- **G1 passes** if a node-specific cost term (b or c) predicts held-out time clearly better than (a). Proposal: held-out error at least 10% lower, and node costs varying by a coefficient of variation of at least 0.2. Stage 2 then tests cost-aware ranking as planned.
- **G1 fails** if per-row cost is effectively uniform. Then "score per cost" equals "score", and E5 must be reframed. **[decide]** Options:
  1. **Cost classes:** ranking across row types that do differ in cost (landmark vs non-landmark rows, Ψ-only promoted landmarks), if (c) shows they differ.
  2. **A sparse implementation**, where a row's cost grows with its degree, so cost-aware ranking has something to exploit. This is a large engineering step, but it also makes 30K-node graphs cheap.
  3. **Allocation over time:** spend a fixed total cost budget unevenly across snapshots (save in quiet periods, spend on bursts). This extends the adaptive-count result and is cost-aware at the level of steps rather than nodes.

**Early evidence (landmark recheck, 2026-12-15):** removing two-thirds of the recomputed rows changed factorisation time by only 0.2–0.4% at 400 nodes, and the adaptive rule's 16% row saving gave about 2% less factorisation time. Per-step time is almost entirely fixed cost: the landmark products and the Q update over all non-landmarks run whatever is selected. So in the current implementation, **runtime barely depends on which nodes, or how many, are updated**, and G1 is likely to fail. Stage 1 must still confirm this on a quiet machine and at larger sizes. If it is confirmed, the real design choice for E5 is to **restructure the update so that its cost follows the selection** (for example, update Q only for the columns the selected rows touch, and skip unchanged landmark products), before ranking by cost can mean anything.

## Stage 2: the comparison (form depends on G1)

**Policies** (one causal score throughout: the community-profile score frozen in October):
- full updating;
- fixed μ ∈ {5, 10, 16, 25, 50, 100}%, swept, not picked;
- adaptive count (absolute rule, τ calibrated as in October);
- cost-aware: greedy by score ÷ estimated cost until the step's cost budget is used;
- score-only and random, each under the same estimated cost budget per step.

**Shared and mandatory work** (arrivals, landmark work) is deducted from each step's budget first, in the same cost units.

**Regimes:**
- `e4b_mixed` (October);
- **[decide]** a pre-registered *varying-demand* regime, the open question from October (demand varying in size and over time): bursts drawn from a size distribution;
- paper-scale Birth-Death on the GPU, a subset of the policies, if time allows.

**Seeds:** validation 101–110 (tuning τ and cost-model fits only); fresh test seeds 401–430 (30 sequences, since the October curves showed 3 seeds are far too few).

**Measures:**
- NMI and ARI;
- recomputed rows and Ψ columns;
- **measured end-to-end runtime** (quiet machine, threads pinned), with estimated cost reported beside it but never in place of runtime.

**Two required comparisons** (timeline report):
1. quality at matched realised runtime;
2. runtime needed to reach matched quality, from NMI against runtime curves.

**Decision rule [decide with supervisor]:**
- Proposal: cost-aware "improves" if its paired NMI interval at matched runtime is above 0.
- It is "non-inferior and cheaper" if the lower bound is above −δ and its runtime is lower, with δ = 0.01 NMI proposed.
- Paired 95% t-intervals over the 30 test sequences. No benefit is claimed outside the regimes where it is measured.

## Resources

- CPU (laptop, 10 cores): profiling and all 400 to 1,600-node runs. About 300 runs took 18 minutes in October.
- GPU cluster: the paper-scale arm only.

## Open decisions

1. G1 threshold, and the reframing if G1 fails (most likely, from reading the code).
2. Whether to add the varying-demand regime (recommended: it is the question October left open).
3. The tolerance δ, with Kelly.
