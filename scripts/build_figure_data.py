"""
Build the data files of article_figures/updated_results.ipynb (article_figures/updated_data/) from a finished run
of the experiments (a checkout in which experiments/parallel_runner.py ran and merged).

    python scripts/build_figure_data.py --run ~/rerun_text --datasets german,so [--out article_figures/updated_data]

For each dataset it replaces that dataset's part of the data and keeps the other datasets' rows:
  main_runs_all_algorithms.csv   one row per (algorithm, rule, seed) of the main experiment: verdict H / N / T (time
                                 limit), the exact verdict (calibration_results/exact_summary_<ds>.csv at the run's
                                 epsilon), runtime and subgroups. RW and Random have 3 runs per rule (seed = order).
  <ds>_ablation_summary.csv      the run's ablation_results/<ds>_ablation_summary.csv
  <ds>_scalability_rows.csv, <ds>_scalability_attributes.csv   the run's results/ (or graphs/) files, if present
"""
import argparse
import ast
import json
import shutil
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parent.parent
STATUS = {"Homogeneous": "H", "NOT Homogeneous": "N", "TIMEOUT": "T"}


def main_rows(run, ds, config):
    cfg = config["DATASETS"][ds]
    rules = [json.loads(line) for line in open(run / cfg["RULES_FILE"], encoding="utf-8") if line.strip()]
    key = lambda c, t: json.dumps([c, t], sort_keys=True)
    number = {key(r["condition"], r["treatment"]): i for i, r in enumerate(rules, 1)}
    res = pd.read_excel(run / "results" / f"{ds}_homogeneity_results.xlsx")
    res["rule"] = [number.get(key(ast.literal_eval(c), ast.literal_eval(t)))
                   for c, t in zip(res.condition, res.treatment)]
    if res.rule.isna().any():
        raise SystemExit(f"{ds}: {res.rule.isna().sum()} result rows do not match a rule of {cfg['RULES_FILE']}")
    unknown = set(res.homogeneity_status) - set(STATUS)
    if unknown:
        raise SystemExit(f"{ds}: unknown homogeneity_status values {unknown}")
    exact = pd.read_csv(run / "calibration_results" / f"exact_summary_{ds}.csv").set_index("rule")
    eps = cfg["EPSILONS"][0]
    res = res.sort_values("date", kind="stable")
    res["seed"] = res.groupby(["algorithm", "rule"]).cumcount()
    return pd.DataFrame({
        "ds": ds, "algorithm": res.algorithm, "rule": res.rule.astype(int), "seed": res.seed,
        "verdict": res.homogeneity_status.map(STATUS),
        "exact": ["H" if exact.loc[r, "min_eps_new_final"] <= eps else "N" for r in res.rule.astype(int)],
        "run_time_seconds": res.run_time_seconds, "num_subgroups": res.num_subgroups,
    }).sort_values(["algorithm", "rule", "seed"])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="checkout of the finished run")
    ap.add_argument("--datasets", required=True)
    ap.add_argument("--out", default=str(REPO / "article_figures" / "updated_data"))
    args = ap.parse_args()
    run, out = Path(args.run).expanduser(), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    config = json.load(open(run / "configs" / "config.json"))
    datasets = args.datasets.split(",")

    main_path = out / "main_runs_all_algorithms.csv"
    old = pd.read_csv(main_path) if main_path.exists() else pd.DataFrame()
    parts = [old[~old.ds.isin(datasets)]] if len(old) else []
    for ds in datasets:
        m = main_rows(run, ds, config)
        parts.append(m)
        print(f"{ds} main: " + ", ".join(f"{a} {len(g)} runs ({(g.verdict == 'T').sum()} at the time limit)"
                                         for a, g in m.groupby("algorithm")))
    order = {"german": 0, "so": 1, "acs": 2}
    allm = pd.concat(parts, ignore_index=True)
    allm = allm.sort_values(["ds", "algorithm", "rule", "seed"], key=lambda s: s.map(order) if s.name == "ds" else s)
    allm.to_csv(main_path, index=False)
    print("->", main_path)

    for ds in datasets:
        src = run / "ablation_results" / f"{ds}_ablation_summary.csv"
        if src.exists():
            shutil.copy2(src, out / src.name)
            print("->", out / src.name)
        for kind in ("rows", "attributes"):
            name = f"{ds}_scalability_{kind}.csv"
            for folder in ("results", "graphs"):
                if (run / folder / name).exists():
                    shutil.copy2(run / folder / name, out / name)
                    print("->", out / name, f"(from {folder}/)")
                    break


if __name__ == "__main__":
    main()
