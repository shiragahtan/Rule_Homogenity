"""
One rule, many seeds: how often does the RW find the rule's counterexample? Made for Sean's ACS case (Dec 2026): a
rule that the RW of commit a0eb544 accepted with one of his three seeds, although brute force rejects it.

    python experiments/rw_case_test.py --dataset acs --workers 8 \
        --condition '{"Age": 4, "Sex": 2, "With a disability": 2}' --treatment '{"Educational attainment": 23}'

The rule's population: the rows matching every condition predicate, with the condition and treatment attributes
dropped and the 0/1 treatment column added (as preprocessing.prepare_rule_df does for one predicate). The dataset's
delta and epsilon are used unless --delta / --epsilon are given.
  * exact verdict: every subgroup with >= delta rows (exact_min_epsilon.mine), estimated with the size filter;
  * RW variants, each with --seeds seeds (0, 1, ...) plus --extra-seeds:
      current  the config's RW (RW_OPTIONS through RW.rw_settings: learned weights, prefilter, revisit, depth 10)
      old      the RW of commit a0eb544: "weighted8", no options, max_depth 5, the config's ATTRIBUTE_WEIGHTS
Writes calibration_results/rw_case_<dataset>.csv: variant, seed, found, walks_done, checked, the counterexample.
"""
import argparse
import json
import os
import re
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
TREAT = "TempTreatment"
_G = {}


def population(full_df, condition, treatment):
    mask = np.logical_and.reduce([(full_df[a] == v).to_numpy() for a, v in condition.items()])
    (t_attr, t_val), = treatment.items()
    df = full_df[mask].drop(columns=list(condition)).copy()
    df[TREAT] = (df[t_attr] == t_val).astype(int)
    df = df.drop(columns=[t_attr])
    return df.rename(columns=lambda x: re.sub(r'[,:\[\]\{\}"]', "_", x))


def _init(df, outcome, delta, epsilon, ate_all, confounders, variants):
    import RW
    _G.update(RW=RW, df=df, outcome=outcome, delta=delta, epsilon=epsilon, ate_all=ate_all, confounders=confounders,
              variants=variants)


def _run(task):
    variant, seed = task
    t0, details = time.time(), {}
    passed, checked = _G["RW"].check_homogeneity_rw(
        _G["df"], treatment_col=TREAT, outcome_col=_G["outcome"], delta=_G["delta"], epsilon=_G["epsilon"],
        ate_all=_G["ate_all"], seed=seed, details=details, confounders=_G["confounders"], **_G["variants"][variant])
    sub = details["breaking_subgroup"]
    return dict(variant=variant, seed=seed, found=not passed, walks_done=details["walks_done"], checked=checked,
                breaking_subgroup=json.dumps(sub, ensure_ascii=False) if sub else "",
                breaking_cate=details["breaking_cate"], breaking_rows=details["breaking_rows"],
                seconds=round(time.time() - t0, 1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, choices=["so", "acs", "german"])
    ap.add_argument("--condition", required=True, help='JSON, e.g. {"Age": 4, "Sex": 2}')
    ap.add_argument("--treatment", required=True, help='JSON with one predicate')
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--extra-seeds", default="42,43,44", help="also run these seeds (Sean's)")
    ap.add_argument("--variants", default="old,current")
    ap.add_argument("--delta", type=int, default=None)
    ap.add_argument("--epsilon", type=float, default=None)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    os.environ["HOMOGENEITY_DATASET"] = args.dataset  # before the estimator is imported
    sys.path[:0] = [str(REPO / "utils"), str(REPO / "algorithms"), str(REPO / "experiments")]
    from preprocessing import clean_dataset
    from ATE_update import calculate_ate_safe, sanitize_column_name
    from exact_min_epsilon import mine
    import RW

    config = json.load(open(REPO / "configs" / "config.json"))
    ds = config["DATASETS"][args.dataset]
    outcome = sanitize_column_name(ds["TARGET_COLUMN"])
    delta = args.delta or ds["DELTAS"][0]
    epsilon = args.epsilon or ds["EPSILONS"][0]
    confounders = [sanitize_column_name(c) for c in ds["CONFOUNDERS"]]
    full = clean_dataset(pd.read_csv(REPO / ds["FULL_DATASET_PATH"]), outcome_col=ds["TARGET_COLUMN"])
    df = population(full, json.loads(args.condition), json.loads(args.treatment))
    ate_all = calculate_ate_safe(df, TREAT, outcome, delta, confounders=confounders)
    print(f"{args.dataset}: {len(df):,} rows, {int(df[TREAT].sum()):,} treated, effect {ate_all:,.6g}; "
          f"delta {delta}, epsilon {epsilon:,g}", flush=True)

    # exact verdict
    groups = mine(df, delta, exclude=[TREAT, outcome])
    worst, violations = None, 0
    for preds in groups:
        m = np.logical_and.reduce([(df[c] == v).to_numpy() for c, v in preds])
        cate = calculate_ate_safe(df[m], TREAT, outcome, delta, confounders=confounders)
        if not np.isfinite(cate):
            continue
        dev = abs(cate - ate_all)
        violations += dev > epsilon
        if worst is None or dev > worst[0]:
            worst = (dev, preds, cate, int(m.sum()))
    print(f"exact: {len(groups)} subgroups with >= {delta} rows, {violations} deviate by more than epsilon; largest "
          f"deviation {worst[0]:,.6g} in {dict(worst[1])} ({worst[3]:,} rows, effect {worst[2]:,.6g}) -> "
          f"{'NOT homogeneous' if violations else 'homogeneous'}", flush=True)

    variants = {"current": RW.rw_settings(args.dataset, ds, config),
                "old": dict(extension="weighted8", attribute_weights=ds.get("ATTRIBUTE_WEIGHTS", {}), max_depth=5)}
    variants = {v: variants[v] for v in args.variants.split(",")}
    seeds = list(range(args.seeds)) + [int(s) for s in args.extra_seeds.split(",") if s]
    tasks = [(v, s) for v in variants for s in seeds]
    with Pool(args.workers, initializer=_init,
              initargs=(df, outcome, delta, epsilon, ate_all, confounders, variants)) as pool:
        rows = pool.map(_run, tasks)
    res = pd.DataFrame(rows)
    res.insert(0, "exact_violations", violations)
    out = Path(args.out or REPO / "calibration_results" / f"rw_case_{args.dataset}.csv")
    res.to_csv(out, index=False)
    for v, g in res.groupby("variant", sort=False):
        f = g[g.found]
        print(f"{v:8s}: counterexample found with {len(f)} of {len(g)} seeds"
              + (f" (walks needed: median {f.walks_done.median():.0f}, max {f.walks_done.max()})" if len(f) else "")
              + (f"; missed with seeds {g[~g.found].seed.tolist()}" if len(f) < len(g) else "")
              + f"; {g.seconds.median():.0f}s per check")
    print("->", out)


if __name__ == "__main__":
    main()
