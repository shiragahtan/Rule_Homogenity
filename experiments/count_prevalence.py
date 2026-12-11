"""Prevalence per rule from exact per-subgroup files: share of the subgroups the current estimator keeps
(size >= delta, estimable, both arms >= delta/10) whose |effect - rule effect| > epsilon.

    python experiments/count_prevalence.py <dataset> <delta> <epsilon> "<exact dir>/exact/<dataset>_rule*_delta<delta>.csv"

Input: the per-subgroup files of experiments/exact_min_epsilon.py. Output (stdout): one CSV row per rule,
collected in calibration_results/prevalence_current.csv."""
import glob, re, sys
import pandas as pd
ds, delta, eps, pattern = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), sys.argv[4]
rows = []
for f in glob.glob(pattern):
    r = int(re.search(r"rule(\d+)_", f).group(1))
    kept = viol = 0; mx = 0.0
    for c in pd.read_csv(f, usecols=["size", "cate_new", "treated", "control", "dev_new"], chunksize=2_000_000):
        k = c[(c["size"] >= delta) & c.cate_new.notna() & (c[["treated", "control"]].min(axis=1) >= delta / 10)]
        kept += len(k); viol += int((k.dev_new > eps).sum()); mx = max(mx, k.dev_new.max() if len(k) else 0)
    rows.append(dict(dataset=ds, rule=r, delta=delta, epsilon=eps, kept=kept, violating=viol,
                     prevalence_pct=100 * viol / kept if kept else float("nan"), max_dev=mx))
print(pd.DataFrame(rows).sort_values("rule").to_csv(index=False))
