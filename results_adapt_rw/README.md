# Results with the suggested new RW: frozen + adapt (28 Nov 2026)

All RW experiments rerun with `RW_OPTIONS` on (size prefilter + revisit + up to 10 steps), the weights starting from
the frozen per-dataset weights `configs/rw_learned_weights_<ds>.json` and adapting inside each check (variant
`frozen+adapt` in `experiments/rw_fix_variants.py`), with the faster RW code (candidate cache, same results) and a fixed
hash seed. RW rows only; brute force and the other algorithms were not rerun and stay in `results/`.

- `<ds>_homogeneity_results.xlsx`: main experiment (RW and the matching Random baseline rows).
- `<ds>_scalability_rows.csv`, `<ds>_scalability_attributes.csv`: scalability, RW only.
- `all_ablation_rows_adapt_rw.csv`: ε / δ ablation, RW only, all jobs (column `job`).

Old RW vs frozen (`results_new_rw/`) vs frozen + adapt: `calibration_results/rw_old_frozen_adapt_full_runs.csv`
(`python experiments/compare_old_new_rw.py --runs old=~/Rule_Homogenity frozen=~/rw_new adapt=~/rw_adapt --out FILE`).
Paper figures with these rows: `python scripts/make_figures.py --out DIR --rw-run <copy of the repo with these jobs>`.
