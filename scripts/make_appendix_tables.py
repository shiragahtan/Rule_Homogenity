"""
LaTeX rows of the article's appendix rule tables (German Credit, Stack Overflow, ACS) from the current rules files
(condition, treatment, coverage, utility = the rule's overall effect) and the prevalence computed by
experiments/count_prevalence.py (calibration_results/prevalence_current.csv: violating subgroups / all subgroups
of the rule that pass the size filter, at the dataset's delta and epsilon).

    python scripts/make_appendix_tables.py > calibration_results/appendix_tables.tex

Each cell is wrapped in \\shira{...}, as in the article. Only the rows are printed (the table header and caption are
in the article's appendix.tex).
"""
import csv
import json
import re
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
config = json.load(open(REPO / "configs" / "config.json", encoding="utf-8"))
PREV = {(r["dataset"], int(r["rule"])): float(r["prevalence_pct"])
        for r in csv.DictReader(open(REPO / "calibration_results" / "prevalence_current.csv"))}


def tex(s):
    return re.sub(r"([&%$#_{}])", r"\\\1", str(s))


def pct(p):
    """Prevalence in % as in the article: 0%, <0.001%, 0.006%, 0.01%, 2.39%."""
    if p == 0:
        return "0\\%"
    if p < 0.001:
        return "$<$0.001\\%"
    return f"{p:.3f}\\%" if p < 0.01 else f"{p:.2f}\\%"


def s(x):
    return f"\\shira{{{x}}}"


for name, ds_key in [("German Credit", "german"), ("Stack Overflow", "so"), ("ACS", "acs")]:
    ds = config["DATASETS"][ds_key]
    rules = [json.loads(line) for line in open(REPO / ds["RULES_FILE"], encoding="utf-8") if line.strip()]
    print(f"% {name}: {ds['RULES_FILE']}, delta={ds['DELTAS'][0]}, epsilon={ds['EPSILONS'][0]}")
    for i, r in enumerate(rules, 1):
        (ca, cv), = r["condition"].items()
        (ta, tv), = r["treatment"].items()
        util = f"{r['utility']:.4f}" if abs(r["utility"]) < 10 else f"{r['utility']:,.0f}"
        cells = [f"{tex(ca)} = {tex(cv)}", f"{tex(ta)} $\\rightarrow$ {tex(tv)}", f"{r['coverage']:.2f}\\%", util,
                 pct(PREV[(ds_key, i)])]
        print(f"{i} & " + " & ".join(s(c) for c in cells) + " \\\\\n\\hline")
    print()
