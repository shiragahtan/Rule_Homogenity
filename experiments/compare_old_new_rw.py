"""Compare RW full runs on the lab machine: each run is a copy of the repo whose par_runs/jobs hold the RW jobs
(old RW in ~/Rule_Homogenity, new RW with frozen weights in ~/rw_new, frozen + adapt in ~/rw_adapt).
Main vs exact verdicts; ablation / scalability vs the brute-force (FPGrowth) verdict of the same job in the old run.
  python experiments/compare_old_new_rw.py                      # old vs new (frozen), as on 26 Nov
  python experiments/compare_old_new_rw.py --runs old=~/Rule_Homogenity frozen=~/rw_new adapt=~/rw_adapt --out FILE
Output: old_vs_new_rw.csv (copied to calibration_results/rw_old_vs_new_full_runs.csv)."""
import re, argparse
import pandas as pd, glob, os, json
ap = argparse.ArgumentParser()
ap.add_argument("--runs", nargs="+", default=["old=~/Rule_Homogenity", "new=~/rw_new"], help="tag=repo copy")
ap.add_argument("--out", default="~/rw_new/old_vs_new_rw.csv")
a = ap.parse_args()
RUNS = [(r.split("=", 1)[0], os.path.expanduser(r.split("=", 1)[1]) + "/par_runs/jobs") for r in a.runs]
OLD = RUNS[0][1]   # the first run holds the brute-force (FPGrowth) jobs
H = lambda s: str(s).strip() == "Homogeneous"
def rd(p): return pd.read_excel(p) if p.endswith("xlsx") else pd.read_csv(p)
def files(root, pat):
    for d in sorted(glob.glob(f"{root}/{pat}")):
        fs = [f for f in glob.glob(d + "/*") if f.endswith((".csv", ".xlsx"))]
        if fs and os.path.exists(d + "/DONE"):
            df = rd(fs[0])
            if "algorithm" in df and "ablation" not in d: df = df[df.algorithm.isin(["RW", "FPGrowth"])]
            yield os.path.basename(d), df
def row(ds, exp, tag, n, ok, nh, nhf, t):
    return dict(ds=ds, exp=exp, rw=tag, n=n, correct=ok, pct=round(100*ok/max(n,1),1) if n else None, nonH=nh,
                nonH_found=nhf, fp_wrong=n-ok-(nh-nhf), med_sec=round(pd.Series(t).median(),1) if t else None,
                mean_sec=round(pd.Series(t).mean(),1) if t else None)
out = []
cfg = json.load(open(os.path.expanduser("~/rw_new/configs/config.json")))
for ds in ["german", "acs", "so"]:
    ex = pd.read_csv(os.path.expanduser(f"~/Rule_Homogenity/calibration_results/exact_summary_{ds}.csv"))
    rules=[json.loads(l) for l in open(os.path.expanduser(f"~/rw_new/configs/{cfg['DATASETS'][ds]['RULES_FILE'].split('/')[-1]}")) if l.strip()]
    if "rule_text" not in ex: ex["rule_text"]=[f"{list(r['condition'].items())[0][0]}={list(r['condition'].items())[0][1]} | {list(r['treatment'].items())[0][0]}={list(r['treatment'].items())[0][1]}" for r in rules]
    truth = {re.sub(r"\s","",t).replace(".0",""): h for t,h in zip(ex.rule_text, ex.min_eps_new_final <= ex.epsilon)}
    # MAIN vs exact
    for tag, root in RUNS:
        ok = n = nh = nhf = 0; t = []
        for jid, df in files(root, f"{ds}-main-3RW-r*"):
            for s, sec, c, t_ in zip(df.homogeneity_status, df.run_time_seconds, df.condition, df.treatment):
                (ca,cv),=eval(c).items(); (ta,tv),=eval(t_).items(); tr = bool(truth[re.sub(r"\s","",f"{ca}={cv}|{ta}={tv}").replace(".0","")])
                if s not in ("Homogeneous", "NOT Homogeneous"): continue
                n += 1; ok += (H(s) == tr); t.append(sec)
                if not tr: nh += 1; nhf += (not H(s))
        out.append(row(ds, "main vs exact", tag, n, ok, nh, nhf, t))
    # ROWS / ATTRS vs FPGrowth of the same job
    for step in ["rows", "attrs"]:
        fp = {}
        for jid, df in files(OLD, f"{ds}-{step}-*-FPGrowth-r*"):
            s = [x for x in df.status if x in ("Homogeneous", "NOT Homogeneous")]
            if s: fp[jid.replace("FPGrowth", "RW")] = H(s[0])
        for tag, root in RUNS:
            ok = n = nh = nhf = 0; t = []
            for jid, df in files(root, f"{ds}-{step}-*-RW-r*"):
                if jid not in fp: continue
                for s, sec in zip(df.status, df.run_time_seconds):
                    if s not in ("Homogeneous", "NOT Homogeneous"): continue
                    n += 1; ok += (H(s) == fp[jid]); t.append(sec)
                    if not fp[jid]: nh += 1; nhf += (not H(s))
            out.append(row(ds, f"{step} vs FP", tag, n, ok, nh, nhf, t))
    # ABLATION vs FPGrowth of the same job
    fp = {}
    for jid, df in files(OLD, f"{ds}-ablation-*"):
        f = df[df.algorithm == "FPGrowth"]
        if len(f) and str(f.is_homogeneous.iloc[0]) in ("True", "False"): fp[jid] = str(f.is_homogeneous.iloc[0]) == "True"
    for tag, root in RUNS:
        ok = n = nh = nhf = 0; t = []
        for jid, df in files(root, f"{ds}-ablation-*"):
            if jid not in fp: continue
            df = df[df.algorithm == "RW_Direct"]
            for s, sec in zip(df.is_homogeneous, df.runtime_seconds):
                if str(s) not in ("True", "False"): continue
                h = str(s) == "True"; n += 1; ok += (h == fp[jid]); t.append(sec)
                if not fp[jid]: nh += 1; nhf += (not h)
        out.append(row(ds, "ablation vs FP", tag, n, ok, nh, nhf, t))
r = pd.DataFrame(out); print(r.to_string()); r.to_csv(os.path.expanduser(a.out), index=False)
