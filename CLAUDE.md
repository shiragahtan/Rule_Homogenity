# Rule homogeneity project: notes for Claude and for the team

Paper: "The Cost of Homogeneity in Prescription Causal Rules". Repo: `shiragahtan/Rule_Homogenity`.
**Working branch: `dowhy-cate-estimator`** (not `master`). Do not commit to `master`.

## What the project does
A prescription rule is "condition ⇒ treatment" (e.g. `Gender=Male ⇒ Exercise=3-4 times per week`). It is
**homogeneous** for (δ, ε) when every subgroup (a conjunction of attribute=value predicates with at least δ rows)
has an effect within ε of the rule's overall effect. The exact smallest ε of a rule = the largest deviation over
all subgroups. Datasets: German Credit, Stack Overflow (SO), ACS.

## Requirements from the instructor (Brit)
- Effect = DoWhy CATE (linear regression), `common_causes = IMMUTABLE_ATTRIBUTES` (config `CONFOUNDERS`).
- Size filter: in every subgroup, each treatment side needs at least δ/10 rows (`MIN_ARM_DELTA_DIVISOR = 10`).
  It applies to subgroups AND to the rule's overall effect (changed at Sean's request; a rule failing it is not
  evaluable). No p-value filter.
- Negative-effect rules are replaced. At least 10% of a rule's population must be treated.
- Each dataset's list of 10 rules: **5 homogeneous and 5 non-homogeneous**, chosen by a procedure we can explain
  (coverage at least X%, highest effect).

## Parameters: `configs/config.json` and the article's dataset table (Dec 2026)
German δ=50, ε=0.77 | SO δ=100, ε=473,000 | ACS δ=100, ε=66,000 (originally 0.5 / 520,000 / 17,500). RW default k=2000 walks; walk extension "weighted8" (8 predicates drawn by weight, then largest deviation; was "top8").

## Datasets
`datasets/german.csv`, `datasets/stackoverflow.csv`, `datasets/acs.csv`: the only datasets, already filtered by
`scripts/prepare_datasets.py` (no missing values; 10 equal-width bins for continuous attributes; German amount
stays binary at 4,000 DM). Details in
`datasets/README.md`. Filtering is done only there, not in the CATE code.

## Estimator and code map
- `utils/ATE_update.py`: the estimator (`calculate_ate_safe`, `estimate_cate`, `estimate_cate_with_p`).
- `utils/preprocessing.py`: `clean_dataset`, `prepare_rule_df` (binary treatment = attribute equals the prescribed
  value; text columns KEEP their values: never replaced by made-up numbers, Brit Dec 2026; DoWhy one-hot encodes
  them in the regression; `preprocessing.as_numeric` one-hot encodes for code that needs numbers: rank check, Causal
  Forest, WTE). Confounders that are constant in a subgroup are dropped before the regression.
- `algorithms/`: BruteForce, RW (random walks, attribute weights from `ATTRIBUTE_WEIGHTS` in the config; RW is a
  lower bound), greedy, random, causal forest. `algorithms/main.py` is the main runner.
- `experiments/exact_min_epsilon.py` + `analyze_exact.py`: exact per-subgroup effects and exact smallest ε.
- `experiments/generate_candidate_rules.py` → `candidate_homogeneity.py` → `select_rules.py`: the rule selection
  pipeline (candidates, exact homogeneity check, 5 + 5 choice). Outputs are in `calibration_results/`.
- `scripts/run_on_machine.sh <step>`: the steps to run on the lab machine (preflight, main, ablation,
  scalability, benchmarks, exact_so, candidates, collect). `scripts/preflight.py` checks the setup.
- `configs/config.json` and the rule files `configs/*Chosen10Treatments.json` (one JSON rule per line).

## Current state (Nov 2026; the meeting summary is `project_summary.html` in the parent folder)
- Rule lists rebuilt on the new data (skill `select-rules`), with ε as close to Table 3 as gives about half
  homogeneous: German ε 0.5 (5 H / 5 N), ACS ε 66,000 (4 / 6), SO ε 473,000 (6 / 4; same 10 rules as before).
  Candidates: `calibration_results/candidates_eqwidth/`; exact verdicts: `calibration_results/exact_summary_<ds>.csv`.
- RW comparison (`calibration_results/rw_accuracy_<ds>.csv`): top8 vs weighted8 correct German 100/100%,
  ACS 80/100%, SO 60/60%. On SO, RW misses the 4 non-homogeneous rules: their violating subgroups have 4-12
  predicates and almost all exactly δ/10 = 10 treated rows. With ≥ 15 treated rows per arm, 9 of the 10 SO rules
  would be homogeneous, so these violations are mostly small-sample noise.
- RW fixes (`experiments/rw_fix_variants.py`, options in `algorithms/RW.py`, all off by default): longer walks
  (`max_depth`), `revisit`, `arm_prefilter`, Sean's `learned_weights` (start 1/n, grow with the effect change).
  Suggested to the instructor: learned weights + arm prefilter (SO: finds 8 of 12 misses instead of 1; German and
  ACS stay 100% correct). Not the default until she approves; results in `calibration_results/rw_fix_*.csv`,
  `rw_learned*_*.csv`.
- Full experiments on the new data run on the lab machine in parallel (`experiments/parallel_runner.py`, skill
  `full-experiments`), because brute force now takes up to its 1-hour timeout per rule. `algorithms/main.py` ran
  only RW until Nov 2026 (hard-coded list); it now runs `ALGORITHM_NAMES` from the config.
- Ablation ε values changed (Nov 2026, user-approved) to span the rules' smallest ε: ACS 20k-120k (fixed 66k),
  SO 20k-75k (fixed 150k, see the comment in `experiments/ablation_study.py`).
- Meeting 24 Nov 2026: Brit approved the new RW = learned weights + prefilter + revisit + longer walks, with
  weights normalized (sum 1), one set per dataset, learned once and shared by all rules and walks. Implemented:
  `experiments/learn_rw_weights.py` (10 candidate rules not among the test rules, 500 walks each) ->
  `configs/rw_learned_weights_<ds>.json`; test variant `frozen` in `rw_fix_variants.py`, results
  `calibration_results/rw_frozen_<ds>.csv`: German 100%, ACS 100%, SO 80% (6 of 12 non-H runs found; per-check
  learning finds 9 of 12). Not the default yet: the learning details are being confirmed with Brit.
- Size filter stays δ/10; AllSubgroups runtimes dropped from the paper; ACS ε stays 66,000.
- Full rerun with the new RW (26 Nov 2026, `RW_OPTIONS` on, 1,830 RW jobs, `experiments/compare_old_new_rw.py` ->
  `calibration_results/rw_old_vs_new_full_runs.csv`): never worse than the old RW, 0 false alarms. Main SO 63% -> 87%
  (8 of 12 non-H found instead of 1), German/ACS 100%; SO ablation 97.8% -> 98.9%; German rows 98.9% -> 99.8%;
  about 2-4x slower. Awaiting Brit's approval to use it in the paper. New RW outputs: `results_new_rw/`.
- Weight-method test (28 Nov 2026, `rw_fix_variants.py`, non-homogeneous rules x 10 seeds; non-H runs found,
  German/50, ACS/60, SO/40): old RW 50/60/3, config weights + new walk 50/60/10, frozen 50/60/19,
  **frozen + adapt 50/60/25 (suggested)**, per-check learned 48/60/25. Files `calibration_results/rw_methods10_*.csv`,
  `rw_seeds10_so.csv`. Full experiments (old run) are in `results/`; only the SO benchmarks are still running.
- RW speed (28 Nov 2026): ~80% of a check's time was the candidate filter (size / arm checks over all rows), redone
  at every step even for subgroups already seen. `algorithms/RW.py` now caches the candidates of each subgroup:
  identical results (checked with a fixed hash seed), ACS with the new options 2-3x faster. RW's walks varied from
  run to run with Python's hash randomization (verdicts did not); parallel_runner jobs now get `PYTHONHASHSEED=0`.
- Paper figures without Jupyter: `scripts/make_figures.py --out DIR [--rw-run COPY]` (RW rows of a rerun copy
  replace the old RW rows; also writes PNGs). Notebook: the stale "exclude ACS rule 10" filter was removed.
- Benchmarks (Problems 2-3): `problem_2_3_algorithms/run_benchmarks_parallel.py` runs one process per (rule, value)
  (same workers and outputs as run_all_benchmarks.py, checked by replaying the ACS results). Open questions for
  Brit: SO uses `problem_2_3_algorithms/Chosen10Treatments.json` (an older SO list, as in the original code), not
  the paper's SO rules; ACS Problem 2 uses ε 5k-20k (the old ablation values). SO Problem 3 is very slow: each of
  its ~20 search steps reruns the full brute-force check (no reuse between steps), so a task took 15-19 h at
  δ = 3,000 and may take about two weeks at δ = 500 (estimated from the ablation brute-force times).
- Frozen + adapt full rerun (28 Nov 2026, with the cache; outputs `results_adapt_rw/`, comparison
  `calibration_results/rw_old_frozen_adapt_full_runs.csv`): same verdicts as the frozen rerun (never worse than the
  old RW, 0 false alarms, SO main 8 of 12 non-H found) and about as fast as the old RW (ACS ablation 24x faster than
  brute force, old RW 13x). Same-load test (`rw_speed_<ds>.csv`, all rules x 5 seeds, every variant with the cache):
  the full suggestion (prefilter + revisit + depth 10) is the fastest version on every dataset, faster than the old
  RW (German 49 -> 36 s, ACS 41 -> 29 s, SO 248 -> 200 s): with revisit, fewer new subgroups need an estimate.
- Learning setup check (`rw_weights_{big,testrules}_<ds>.csv`, weight sets in `calibration_results/rw_weight_sets/`):
  4x the budget (20 other rules x 1,000 walks) or learning on the 10 test rules finds no more violations (German and
  ACS 100%, SO 18-25 of 40 against 19 / 25, within the noise); rank correlation with the current weights 0.80-1.00.
  Suggested: keep 10 other rules x 500 walks.
- Revisit costs accuracy on SO (29 Nov 2026, `rw_speed_so.csv` seeds 0-4 + `rw_speed_so_seeds5to9.csv`, 4 non-H SO
  rules x 10 seeds, frozen + adapt weights + prefilter): no revisit 30 of 40 found (depth 5) / 29 (depth 10), with
  revisit 22. The difference is SO rule 3 (5-7 of 10 without revisit, 0 with it). Without revisit an SO check takes
  330-350 s instead of 200 s (old RW 248 s); German/ACS stay 100% and about as fast as the old RW. Suggested to Brit:
  drop revisit (needs one more full rerun, about a day).

- 1 Dec 2026 (decided with the user): the SO benchmarks (Problems 2-3) are dropped and were stopped. Revisit stays on
  (full rerun without revisit, `calibration_results/rw_old_adapt_norev_full_runs.csv`: SO main 7 of 12 non-H found
  against 8 with revisit, SO ablation 100% against 98.9%, mean SO check 403 s against 287 s, so about even). **The only
  open decision is the weights method: frozen (one set per dataset, learned once) or learned from scratch in every
  check.** Full reruns of both with the current code and prefilter + revisit + depth 10 run on the machine in
  `~/rw_cmp_frozen` and `~/rw_cmp_learned` (RW_OPTIONS `{"weights": "learned", ...}` and `{"learned_weights": true, ...}`);
  compare with `experiments/compare_old_new_rw.py --runs old=~/Rule_Homogenity frozen=~/rw_cmp_frozen learned=~/rw_cmp_learned`.

- 4 Dec 2026, weights-method reruns done (`calibration_results/rw_weights_methods_full_runs.csv`, all 1,830 runs each,
  0 failed): frozen vs learned for every rule are almost tied. SO main 6 vs 7 of 12 non-H found (old RW 1, frozen + adapt
  8), SO ablation 99.6% vs 99.3%, German rows 99.8% vs 99.2%, ACS 100% both, 0 false alarms; mean SO check 358 s vs
  257 s. Figures for both on the machine in `~/figs/frozen_new`, `~/figs/learned`. The choice is still open.

- 6 Dec 2026, Brit chose the weights **learned in every check** (Sean's method). Frozen weights get one sentence in the
  paper ("we tried it; it was not more useful"). `configs/config.json` now sets `RW_OPTIONS`
  `{"learned_weights": true, "arm_prefilter": true, "revisit": true, "max_depth": 10}`, so a plain run uses the chosen
  RW. Its results are the `learned` rows of `rw_weights_methods_full_runs.csv`; figures in `~/figs/learned`. The paper
  is updated to match the code (not the other way round).

## Working rules
- Run heavy experiments (exact SO, runtimes) on the lab machine in a tmux session, not locally.
- Ask before any outward action (push, force push, email). Never touch or pop the existing git stash
  `cate-dowhy-changes` on `master`.
- Explain things simply, in English, and keep answers short.
- Commit message trailer: `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.
- Big result folders are git-ignored (`calibration_results/exact_so/`, `logs/`).

- 13 Dec 2026: Brit decided that category (text) values are used as they are, not as made-up numbers (the old
  first-appearance codes made the CATE depend on the numbering, e.g. German rule 10: 0.128 vs 0.114). Every German
  and SO effect changes (German rule 1: 0.268 -> 0.225; SO rule 3 becomes negative), so the rule lists, the exact
  verdicts and all German/SO experiments must be redone. ACS is numeric and unchanged. Figures: bigger fonts,
  y axis "Precision", no T/O in Fig. 2 (timed-out bars are left out, 0% shown as a short stub).

- 17 Dec 2026, text-values rerun done (lab `~/rerun_text`, 1,218 jobs, 0 failed; all decisions in
  `calibration_results/rerun_decisions.txt`). Every rule meets: coverage >= 50%, effect > 0, >= 10% treated (SO rules
  2, 4, 5, 7 replaced). German ε 0.5 -> 0.77 (5 H / 5 N); SO ε stays 473,000 (5 H / 5 N). Ablation ε: German 1-20,
  SO 26k-71k (δ experiment 190,000). Results: German RW 30/30 correct, 9x faster than brute force; SO RW 22/30
  (precision 65%, specificity 47%; misses rules 5 and 6); SO ablation agreement 93-100%, 80% at δ = 1%; SO k sweep
  63% (k=500) -> 90% (k=6,500). Figures: `article_figures/updated_results.ipynb` (run on the lab by exporting its code
  cells, no Jupyter there); appendix rule rows: `scripts/make_appendix_tables.py`. Paper updated to match (pending push).
