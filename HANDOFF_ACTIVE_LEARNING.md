# Handoff: choosing synthesis runs with the surrogate (active-learning replay)

Status: design note, 2026-11-19. Nothing here has run yet. Owner to be agreed
(models side: `wa-hls4ml-models`; data side: `wa-hls4ml-search`).

## The question

Can the surrogate choose which designs to synthesize, and reach the paper's accuracy
with a small fraction of the synthesis hours we spent?

We can answer it **without synthesizing anything**: replay the choice on data we
already have. Hide the archived results, start from a small seed set, let each
selection rule "synthesize" a batch by looking up the stored result, retrain, and
record accuracy against the synthesis hours spent.

## Why now

- **We overspent where it mattered least.** 433,800 of the 527,293 designs are the
  exhaustive Cartesian sweep at depths 1-3 (paper, Table 1). At the ~20 min median
  (Sec. 2, Statistics) that is on the order of 145K synthesis-hours, and in-distribution
  R² is already above 0.999 (Table 2).
- **Sum-decomposition changes what must be covered.** The model predicts a per-layer
  cost and sums it, and trained on depths {1,2} it holds latency R² 0.985 at depth 10
  (Table 3). Coverage of *layer contexts* (input width, output width, bitwidth,
  activation, RF) may matter more than coverage of whole networks.
- **Small, well-chosen data transfers.** Fine-tuning only the readout head from a
  45 nm prior reaches latency R² 0.995 and area R² 0.970 on GF22FDX with ~10 % of the
  45 nm data (Table 4).
- **The budget collapsed.** Genesis licenses expired; Catapult Ultra gives 5 seats, so
  5 designs run at once: about 50 a day at 2.5 h per design. The next node (cryogenic
  GF22FDX, paper Conclusions) will be built under this budget, so each design must count.

## What to measure

Main output: one figure per experiment, **test R² (and SMAPE) for area and latency
against cumulative synthesis-hours**, one curve per selection rule, mean ± spread over
4 seeds (the paper's seed count). Summaries:

- synthesis-hours to reach a target (R² ≥ 0.99, and within 0.001 of the full-data model);
- area under the learning curve;
- error on the test designs that lie on or near the true area-latency Pareto front,
  since design-space exploration uses the surrogate there.

## Experiments, cheapest and most useful first

| | Pool (hidden, selectable) | Fixed test set | Question |
|---|---|---|---|
| **A. Depth** | 45 nm L=1,2 Cartesian (28,800) | 45 nm L=3 (405,000; or a fixed 65K sample) and L=4-10 LHS | Which shallow designs best teach the per-layer model to extrapolate? Small pool, cheap retraining: run first. |
| **B. Transfer** | GF22FDX L=1,2 (1,800 + 2-layer LHS) | GF22FDX L=3, the paper's 8,000-design held-out set | How few, and which, 22 nm designs reach area R² 0.97 from the 45 nm prior (head-only fine-tune)? Closest to the cryogenic-node use case. |
| **C. Interpolation** | 45 nm L=1-3 train split (303,660) | the paper's 65,070 test split (seed 42) | How much of the Cartesian sweep was needed? Largest pool; run last, or on a subsample. |

Use the paper's splits and seeds so the full-data numbers in Tables 2-4 are the
ceiling each curve should approach.

## Selection rules to compare

Baselines:
- **R0 Random** over the pool.
- **R1 LHS** over the design axes, snapped to the grid (how the deep groups were built).

Model-free:
- **R2 Layer-context coverage**: greedily pick designs that add the most per-layer
  contexts not yet in the training set. Tests whether sum-decomposition makes this enough.

Model-based (refit after every batch):
- **R3 Ensemble disagreement**: variance of the 4 seed models' log-predictions.
- **R4 Disagreement per hour**: R3 divided by predicted synthesis cost (a cost head or a
  small separate regressor trained on the same rounds).
- **R5 Disagreement plus diversity**: R3 or R4 scores, then a k-centre pass in the
  model's layer-embedding space so one batch does not cluster (batch-mode selection).
- **R6 Pareto-weighted**: R4 weighted toward designs predicted near the area-latency front.

Batch size: a fixed share of the pool per round (e.g. 1 %), the same for every rule, so
retraining cost stays bounded; report hours, not rounds, on the x-axis. Seed set: the
same random 1 % for every rule within a seed.

## Data preparation

1. **Synthesis cost per design.** Reports have no time field. Each tarball's
   `catapult_native/Catapult/myproject.v1/messages.txt` has one
   `Completed transformation '<step>' ... elapsed time <s> seconds ... peak memory usage <kB>`
   line per step; their sum is the Catapult time and the max is the peak memory. Note
   the archive tarballs are large (nangate45 ~4.9 TB): parse in a batch job, keep
   `(run, stem, catapult_s, peak_kb)` in one table, and sanity-check against the GNU
   parallel joblogs where scratch still has them (`make sweep-estimate` reads those).
   A tool for this belongs in `wa-hls4ml-search/slurm/tools/` (facts only, read-only).
   Done: `make design-cost` in wa-hls4ml-search; the table for all 484,592 nangate45
   designs is `nangate45/design_cost_nangate45.tsv` in the archive (columns in the
   archive README). For 837 3-layer designs listed as `tarball_first_attempt` in
   `nangate45/corrections_20261122/corrected_designs.tsv` the time is from an earlier
   attempt of the same design.
2. **Pools and test sets** from the existing split builders in
   `wa-hls4ml-models/dataset/` (`build_split_generic.py`, `build_22nm_splits.py`),
   plus a design-index column so a rule can name what it picks.
   Done: `wa-hls4ml-models/active_learning/prep_groups.py` writes numpy per depth with
   (run, stem) ids. Use a build from 2026-11-22 or later (`$SCRATCH/al_replay/raw_20261122`,
   about 2 minutes per rebuild for 3 layers): 2,703 3-layer designs were resynthesised on
   2026-11-20 to 22, and 19 of them (`run_20260604_173538_d4da9e4b`) held the report of
   another network before, so builds from before then (`raw`, `raw_actfix`) have stale
   labels for 2,256 3-layer rows and wrong features for those 19.

## Model and training

- The 1.70M sum-decomposition model (`GNN/run_sumdecomp.py`), the cheap one that still
  extrapolates best in Table 3. Same hyperparameters across rules.
- Warm-start each round from the previous round's weights with a short schedule, and do
  one full retrain at the end of each curve to check warm starts did not bias it.
- For B, the paper's head-only fine-tune (`--finetune-from` + `--freeze-encoder`) from
  the 45 nm {1-5} prior.
- GPU cost per round is not known yet: time one round of A before sizing B and C.

## How the winning rule would run for real

It fits the sweep flow without changing it:

1. A **facts tool** (script) scores candidates: ensemble disagreement, predicted cost,
   coverage gain. It does not decide.
2. The **agent or person decides** what a script should not: the objective (overall
   accuracy, the Pareto front, a new node), the batch size given seats and queues, and
   when the gain per synthesis-hour is too small to continue.
3. The batch is written as a **frozen candidates file** in the archive and a new catalog
   row points at it (catalog rows already support candidates files), so provenance stays
   append-only and stems stay stable.
4. Then the usual path: `make sweep-check`, a yes, `make sweep`, `make sweep-watch`,
   archive, retrain, next round.

## Decisions for the owner

- Who runs it, and where the replay code lives (`wa-hls4ml-models` is the natural home;
  the cost-extraction tool goes in `wa-hls4ml-search`).
- Whether experiment C runs on the full 303K pool or a subsample.
- Whether the result goes into this paper (as a section or appendix) or a follow-up.

## Pointers

- Paper source: `hls4ml-asic-surrogate-fastml-2026/` (Sec. 2 dataset, Sec. 4 generalization).
- Archive: `/global/cfs/cdirs/amsc011/shared/wa-hls4ml-catapult/{nangate45,gf22fdx}/run_*/{reports,tarballs}`;
  which run is which group: `wa-hls4ml-search/slurm/PROVENANCE.md`.
- Sweep flow: `wa-hls4ml-search/SWEEP_GUIDE.md`; catalog `wa-hls4ml-search/slurm/sweeps.tsv`.
- Models: `wa-hls4ml-models/GNN/run_sumdecomp.py`, `wa-hls4ml-models/dataset/build_split_generic.py`,
  reports `wa-hls4ml-models/REPORT_*.md`.
