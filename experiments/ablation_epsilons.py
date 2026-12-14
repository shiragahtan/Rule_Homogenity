"""
Exact smallest epsilon of every rule at the ablation's delta (a percentage of the rule's rows, computed as
experiments/ablation_study.py does: int(rows * percentage)), and the ablation epsilon values chosen from it.

    python experiments/ablation_epsilons.py --dataset german --workers 44 --set --fixed main

Why a separate script: finalize_rule_lists.py --ablation reads the rules' exact per-subgroup files, which hold only
subgroups with at least the main delta rows. That is enough when the ablation's delta is larger (SO: 5% of a rule's
rows is about 1,500 rows, the main delta 100), but not for German, where 5% of a rule's 530-960 rows is 26-48 rows,
below the main 50. Here every subgroup is mined and estimated (candidate_homogeneity.check_rule without early exit:
the same subgroups, estimator and size filter as the brute force).

Writes calibration_results/ablation_min_epsilon_<dataset>.csv (rule, delta_pct, delta, rows, min_epsilon, subgroups,
seconds; an interrupted run resumes). With --set, the dataset's _ABLATION_PARAMS in experiments/ablation_study.py
by the agreed rule (as finalize_rule_lists.py --ablation): epsilon experiment (delta 5%) -> 5 values from just below
the smallest to just above the largest smallest-epsilon, with the quartiles between; delta experiment -> --fixed:
"main" (the dataset's main epsilon, as German and ACS always used) or a number. Logged to rerun_decisions.txt.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
sys.path.append(str(REPO / "utils"))
sys.path.append(str(REPO / "experiments"))
from preprocessing import clean_dataset, prepare_rule_df  # noqa: E402
from candidate_homogeneity import check_rule  # noqa: E402
from finalize_rule_lists import (ABLATION_DELTAS, ABLATION_FIXED_DELTA, clean_number, log, round_sig,  # noqa: E402
                                 set_ablation_values)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, choices=["so", "acs", "german"])
    ap.add_argument("--percentages", default="0.05,0.1", help=f"ablation deltas to compute (all: {ABLATION_DELTAS})")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--set", action="store_true", help="write the ablation values into experiments/ablation_study.py")
    ap.add_argument("--fixed", default="main", help='epsilon of the delta experiment: "main" or a number')
    args = ap.parse_args()

    from ATE_update import EstimationError, sanitize_column_name
    config = json.load(open(REPO / "configs" / "config.json"))
    ds = config["DATASETS"][args.dataset]
    treat, outcome = config["TREATMENT_COL"], ds["TARGET_COLUMN"]
    confounders = [sanitize_column_name(c) for c in ds["CONFOUNDERS"]]
    encode = args.dataset != "acs"
    full_df = clean_dataset(pd.read_csv(REPO / ds["FULL_DATASET_PATH"]), outcome_col=outcome)
    rules = [json.loads(line) for line in open(REPO / ds["RULES_FILE"], encoding="utf-8") if line.strip()]
    pcts = [float(p) for p in args.percentages.split(",")]

    out = REPO / "calibration_results" / f"ablation_min_epsilon_{args.dataset}.csv"
    rows = pd.read_csv(out).to_dict("records") if out.exists() else []
    done = {(int(r["rule"]), round(float(r["delta_pct"]), 4)) for r in rows}
    for i, rule in enumerate(rules, 1):
        n = len(prepare_rule_df(full_df, rule, treat, encode=encode))
        for p in pcts:
            if (i, round(p, 4)) in done:
                continue
            delta = max(1, int(n * p))
            try:
                _, dev, checked, secs = check_rule(full_df, rule, treat, outcome, confounders, encode, delta, np.inf,
                                                   args.workers, early_exit=False)
            except EstimationError as e:  # the rule's own population fails the size filter: the ablation skips it
                dev, checked, secs = np.nan, 0, 0.0
                print(f"  rule {i} at delta {p:.0%}: not evaluable ({e})", flush=True)
            rows.append(dict(rule=i, delta_pct=p, delta=delta, rows=n, min_epsilon=dev if checked else np.nan,
                             subgroups=checked, seconds=round(secs)))
            pd.DataFrame(rows).to_csv(out, index=False)
            print(f"  rule {i}: {n} rows, delta {p:.0%} = {delta} rows: smallest epsilon {dev:.4g} "
                  f"({checked:,} subgroups, {secs:.0f}s)", flush=True)

    res = pd.DataFrame(rows)
    m = {p: res[np.isclose(res.delta_pct, p)].set_index("rule").min_epsilon for p in sorted(set(res.delta_pct))}
    print(pd.DataFrame(m).to_string())
    if not args.set:
        return
    m5 = m[ABLATION_FIXED_DELTA].dropna().sort_values().to_numpy()
    lo, hi = round_sig(0.8 * m5.min(), 2, up=False), round_sig(1.05 * m5.max(), 2, up=True)
    mid = [round_sig(q, 2, up=False) for q in np.quantile(m5, [0.25, 0.5, 0.75])]
    values = sorted({clean_number(v) for v in [lo, *mid, hi]})
    fixed = clean_number(ds["EPSILONS"][0] if args.fixed == "main" else float(args.fixed))
    counts_eps = [int((m5 <= v).sum()) for v in values]
    counts_delta = {f"{p:.0%}": int((s <= fixed).sum()) for p, s in m.items()}
    log(f"{args.dataset} ablation: epsilon values {values} (homogeneous at delta 5%: {counts_eps}); delta experiment "
        f"epsilon {fixed:g} ({'main epsilon' if args.fixed == 'main' else 'given'}; homogeneous at {counts_delta})", False)
    set_ablation_values(args.dataset, values, fixed)


if __name__ == "__main__":
    main()
