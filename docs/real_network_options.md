# Real and semi-synthetic networks with membership change (options, 23 Dec 2026)

**Need.** Birth-30K favours the community profile (edges redrawn from current memberships,
94% churn). The high-school pilot has no movers (fixed classes). We need data where nodes
genuinely change group, ideally with realistic edge persistence, to test whether the
profile's advantage generalises. Status: proposal for Arshad and Codex; nothing downloaded.

**Finding from the literature search.** Real temporal networks with *time-varying*
ground-truth communities are scarce. Papers say most temporal datasets carry no node labels
over time and use synthetic or semi-synthetic data instead
([LAGO/L-modularity](https://arxiv.org/html/2510.00741v1),
[Challenges in community discovery on temporal networks](https://arxiv.org/pdf/1907.11435)).
Where real labels exist (DBLP, Enron, SocioPatterns schools, email-Eu-core departments) they
are fixed, absent or derived from venue metadata. Several studies build ground truth only
where a label is explicit, e.g. APS journals by research area
([iris.cnr.it study](https://iris.cnr.it/bitstream/20.500.14243/397831/1/prod_454271-doc_175035.pdf)).

## Options, in recommended order

1. **Semi-synthetic: planted moves on real backbones (recommended first).**
   Keep a real contact or email network and its real labels; at each step move a known
   fraction of nodes (e.g. 5–15%) to another group and rewire only *their* edges towards
   the new group, degree-preserving, while the rest of the network keeps its real temporal
   edges. Prior work does this kind of embedding: block-model communities inserted into the
   real email-Eu-core network to test splits and merges
   ([ensemble change detection](https://arxiv.org/pdf/1708.08136)).
   - Backbones: the high-school contacts we already have (327 students, 5 days, 72% daily
     churn), and [SNAP email-Eu-core-temporal](https://snap.stanford.edu/data/email-Eu-core-temporal.html)
     (986 nodes, 332,334 timestamped emails over 803 days; department labels via the static
     email-Eu-core dataset; cite Paranjape, Benson and Leskovec, WSDM 2017; no licence stated).
   - Why: tests a *low-churn* regime (stayers keep most edges), the opposite of Birth-30K.
     Our toy simulation predicts Eq. 14's links term works there too, so this is a fair test
     rather than one tilted towards the profile.
   - Must be described as semi-synthetic, with the move rate and rewiring rule stated.

2. **A second generator with different mechanics.**
   [RDyn](https://github.com/GiulioRossetti/RDyn) (Rossetti, J. Complex Networks 2017,
   doi:10.1093/comnet/cnx016; BSD-2; `pip install rdyn`, also wrapped by
   [cdlib](https://cdlib.readthedocs.io/en/stable/reference/bench/cdlib.benchmark.RDyn.html))
   produces evolving partitions with merges and splits and edges that persist between
   steps. Its pinned dependencies are old (networkx 1.11), so expect setup work; the cdlib
   wrapper may be easier. Alternatives: Greene et al.'s dynamic LFR (randomly reassigns 20%
   of memberships) and [DynBenchmark](https://arxiv.org/pdf/2510.06245) (2025).
   - Why: separates "the profile works" from "Birth-Death happens to suit it".

3. **Real labels, no movers (stability only).** SocioPatterns primary school: like the
   high school, classes are fixed, so it tests robustness to contact noise, not change
   detection. Useful as a second real network for that question only.

4. **Not recommended now.** Deriving time-varying labels from metadata (DBLP venues per
   year, APS research areas): noisy labels and a large data-engineering effort.

## Suggested next step
Build option 1 on the high-school backbone first (data already local, CPU only), with move
rates 5%, 10% and 15% and the paired policies of the confirmation protocol (profile, causal
Eq. 14, random, full). Write the protocol in the design log before running.
