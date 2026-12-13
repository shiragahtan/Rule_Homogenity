"""
Turn a finished rule selection into the files every experiment reads, with the choices made by the agreed rules
(skill select-rules), and log each choice to calibration_results/rerun_decisions.txt.

    python experiments/finalize_rule_lists.py --dataset german --rules <selected json> --exact-dir <dir>/exact
    python experiments/finalize_rule_lists.py --dataset so --rules <proposal json> --exact-dir <dir>/exact --ablation
    (--dry-run: print the decisions, write nothing)

Input: the 10 rules (one JSON per line, in their final order) and the exact per-subgroup files of those rules
(experiments/exact_min_epsilon.py --rules-file <same file>, at the configured delta).

1. Exact smallest epsilon of every rule (the subgroups the estimator keeps: >= delta rows, estimable, each treatment
   arm >= delta / MIN_ARM_DELTA_DIVISOR rows) and the rule's effect.
2. Epsilon: the configured one is kept when 4 to 6 of the 10 rules are homogeneous at it (instructor: about half and
   half, 6/4 or 4/6 is fine); otherwise the value nearest to it that gives 4 to 6, with 2 significant digits
   (more when needed to stay between two rules' smallest epsilon). --epsilon forces a value.
3. Writes the dataset's RULES_FILE (utility = the rule's effect with the current estimator, coverage = percent of
   the data), the number in EPSILONS of configs/config.json (only the number is edited, the file's formatting is
   kept), and calibration_results/exact_summary_<dataset>.csv (experiments/analyze_exact.py at that epsilon).
4. --ablation: the epsilon values of the dataset's ablation (experiments/ablation_study.py, _ABLATION_PARAMS) from the
   rules' exact smallest epsilon at the ablation's delta (a fraction of each rule's rows), so that the plots go from
   about no rule homogeneous to all homogeneous, as agreed in Nov 2026: epsilon experiment (delta = 5%) -> 5 values
   from just below the smallest to just above the largest smallest-epsilon; delta experiment -> the epsilon at which
   about half of the rules are homogeneous at delta = 1%.
"""
import argparse
import datetime
import json
import math
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
sys.path.append(str(REPO / "utils"))
DECISIONS = REPO / "calibration_results" / "rerun_decisions.txt"
ABLATION_DELTAS = [0.01, 0.02, 0.05, 0.10]  # experiments/ablation_study.py DELTA_PERCENTAGES
ABLATION_FIXED_DELTA = 0.05  # experiments/ablation_study.py FIXED_DELTA_PERCENTAGE


def round_sig(x, sig, up):
    if x <= 0:
        return x
    mag = 10 ** (math.floor(math.log10(x)) - sig + 1)
    return (math.ceil(x / mag) if up else math.floor(x / mag)) * mag


def clean_number(x):
    x = float(f"{x:.12g}")
    return int(x) if x.is_integer() else x


def kept(f, delta, divisor):
    k = (f["size"] >= delta) & f["cate_new"].notna() & (f[["treated", "control"]].min(axis=1) >= delta / divisor)
    return f[k]


def choose_epsilon(min_eps, current, lo=4, hi=6):
    """(epsilon, note): the configured epsilon if lo..hi rules are homogeneous at it, else the nearest value that is."""
    m = np.sort(np.asarray(min_eps, dtype=float))
    n_h = int((m <= current).sum())
    if lo <= n_h <= hi:
        return current, f"kept: {n_h} of {len(m)} homogeneous at {current:g}"
    best = None
    for h in range(lo, hi + 1):  # epsilon in [m[h-1], m[h]) gives exactly h homogeneous rules
        a, b = m[h - 1], (m[h] if h < len(m) else np.inf)
        target = min(max(current, a), np.nextafter(b, -np.inf))
        for sig in range(2, 8):  # fewest significant digits that stay inside the interval
            v = round_sig(target, sig, up=target <= a)
            if a <= v < b:
                break
        else:
            v = target
        if best is None or abs(v - current) < abs(best[0] - current):
            best = (v, h)
    return best[0], f"changed: {n_h} of {len(m)} homogeneous at {current:g}, so {best[0]:g} ({best[1]} homogeneous)"


def log(msg, dry):
    print(msg, flush=True)
    if not dry:
        with open(DECISIONS, "a") as f:
            f.write(f"{datetime.datetime.now():%Y-%m-%d %H:%M} {msg}\n")


def set_config_epsilon(dataset, eps):
    path = REPO / "configs" / "config.json"
    text = path.read_text()
    start = text.index(f'"{dataset}": {{')
    i = text.index('"EPSILONS": [', start)
    j = text.index("]", i)
    inner = text[i + len('"EPSILONS": ['):j]
    new_inner = re.sub(r"[-0-9.eE+]+", lambda _: repr(float(eps)) if dataset != "acs" else str(clean_number(eps)), inner, count=1)
    path.write_text(text[:i + len('"EPSILONS": [')] + new_inner + text[j:])
    assert json.load(open(path))["DATASETS"][dataset]["EPSILONS"][0] == float(eps)


def set_ablation_values(dataset, values, fixed):
    path = REPO / "experiments" / "ablation_study.py"
    text = path.read_text()
    start = text.index(f'    "{dataset}": {{', text.index("_ABLATION_PARAMS = {"))
    end = text.index("    },", start)
    block = text[start:end]
    block = re.sub(r'"EPSILON_VALUES": \[[^\]]*\]', '"EPSILON_VALUES": [' + ", ".join(f"{float(v)!r}" for v in values) + "]", block)
    block = re.sub(r'"FIXED_EPSILON": [-0-9.eE+]+', f'"FIXED_EPSILON": {float(fixed)!r}', block)
    path.write_text(text[:start] + block + text[end:])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, choices=["so", "acs", "german"])
    ap.add_argument("--rules", required=True, help="the 10 rules, one JSON per line, in their final order")
    ap.add_argument("--exact-dir", required=True, help="folder with <dataset>_rule<r>_delta<delta>.csv of these rules")
    ap.add_argument("--epsilon", type=float, default=None, help="force this epsilon")
    ap.add_argument("--ablation", action="store_true", help="also set the dataset's ablation epsilon values")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    config = json.load(open(REPO / "configs" / "config.json"))
    ds = config["DATASETS"][args.dataset]
    delta, eps0 = ds["DELTAS"][0], ds["EPSILONS"][0]
    divisor = config.get("MIN_ARM_DELTA_DIVISOR", 10)
    rules = [json.loads(line) for line in open(args.rules, encoding="utf-8") if line.strip()]
    from preprocessing import clean_dataset
    full = clean_dataset(pd.read_csv(REPO / ds["FULL_DATASET_PATH"]), outcome_col=ds["TARGET_COLUMN"])

    rows = []
    for r, rule in enumerate(rules, 1):
        f = pd.read_csv(Path(args.exact_dir) / f"{args.dataset}_rule{r}_delta{delta}.csv",
                        usecols=["size", "cate_new", "treated", "control", "all_new"])
        effect = float(f.all_new.iloc[0])
        f["dev"] = (f.cate_new - effect).abs()
        (c, v), = rule["condition"].items()
        rows.append(dict(rule=r, effect=effect, rows=int((full[c] == v).sum()),
                         coverage=100 * float((full[c] == v).mean()),
                         min_eps=kept(f, delta, divisor).dev.max(),
                         **{f"min_eps_{p:g}": kept(f, max(delta, int((full[c] == v).sum() * p)), divisor).dev.max()
                            for p in ABLATION_DELTAS}))
    res = pd.DataFrame(rows)
    print(res.to_string(index=False))
    if (res.effect <= 0).any():
        raise SystemExit(f"rules with a non-positive effect: {list(res.rule[res.effect <= 0])} - replace them first")

    if args.epsilon is not None:
        eps, note = args.epsilon, f"forced {args.epsilon:g}"
    else:
        eps, note = choose_epsilon(res.min_eps, eps0)
    eps = clean_number(eps)
    n_h = int((res.min_eps <= eps).sum())
    log(f"{args.dataset}: epsilon {eps:g} ({note}); {n_h} homogeneous / {len(res) - n_h} not; smallest epsilon per rule "
        + ", ".join(f"{r}:{m:.4g}" for r, m in zip(res.rule, res.min_eps)), args.dry_run)

    if args.ablation:
        m5 = res[f"min_eps_{ABLATION_FIXED_DELTA:g}"].dropna().sort_values().to_numpy()
        lo, hi = round_sig(0.8 * m5.min(), 2, up=False), round_sig(1.05 * m5.max(), 2, up=True)
        mid = [round_sig(q, 2, up=False) for q in np.quantile(m5, [0.25, 0.5, 0.75])]
        values = sorted({clean_number(v) for v in [lo, *mid, hi]})
        m1 = res[f"min_eps_{ABLATION_DELTAS[0]:g}"].dropna()
        fixed = clean_number(round_sig(float(np.median(m1)), 2, up=True))
        counts_eps = [int((m5 <= v).sum()) for v in values]
        counts_delta = [int((res[f"min_eps_{p:g}"] <= fixed).sum()) for p in ABLATION_DELTAS]
        log(f"{args.dataset} ablation: epsilon values {values} (homogeneous at delta 5%: {counts_eps}); "
            f"delta experiment epsilon {fixed:g} (homogeneous at delta 1/2/5/10%: {counts_delta})", args.dry_run)
        if not args.dry_run:
            set_ablation_values(args.dataset, values, fixed)

    if args.dry_run:
        return
    with open(REPO / ds["RULES_FILE"], "w", encoding="utf-8") as fh:
        for rule, row in zip(rules, res.itertuples()):
            fh.write(json.dumps({"condition": rule["condition"], "treatment": rule["treatment"],
                                 "utility": row.effect, "coverage": row.coverage}, ensure_ascii=False) + "\n")
    set_config_epsilon(args.dataset, eps)
    subprocess.run([sys.executable, str(REPO / "experiments" / "analyze_exact.py"), "--exact-dir", args.exact_dir,
                    "--dataset", args.dataset, "--epsilon", str(eps), "--rules-file", str(REPO / ds["RULES_FILE"]),
                    "--out", str(REPO / "calibration_results" / f"exact_summary_{args.dataset}.csv")], check=True)
    log(f"{args.dataset}: wrote {ds['RULES_FILE']}, EPSILONS in configs/config.json and "
        f"calibration_results/exact_summary_{args.dataset}.csv", False)


if __name__ == "__main__":
    main()
