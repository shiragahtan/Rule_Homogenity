"""Checks of the RW's options for callers (requests of Sean, Dec 2026): seed, details, settings as arguments, the
public check_homogeneity_rw and the "homogeneity" logger. All are optional: without them nothing changes.
Run from the repo root:  python tests/test_rw_api.py   (or: python -m pytest tests -q)
"""
import contextlib
import io
import logging
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "utils"), str(ROOT / "algorithms")]
import RW  # noqa: E402
from ATE_update import CONFOUNDERS, MIN_ARM_DELTA_DIVISOR, calculate_ate_safe  # noqa: E402

T, Y = "TempTreatment", "y"
DELTA = 100


def make_rule_df(n=3000, seed=0, bump=6.0):
    """Three text attributes; the effect is 1 everywhere except where a = a2 and b = b1 (effect 1 + bump)."""
    rng = np.random.default_rng(seed)
    a, b = rng.choice(["a1", "a2", "a3"], n), rng.choice(["b1", "b2"], n)
    c = rng.choice(["c1", "c2", "c3", "c4"], n)
    t = (rng.random(n) < 0.5).astype(int)
    y = (1.0 + bump * ((a == "a2") & (b == "b1"))) * t + rng.normal(0, 1, n)
    return pd.DataFrame({"a": a, "b": b, "c": c, T: t, Y: y})


def run(df, epsilon, **kw):
    ate_all = calculate_ate_safe(df, T, Y, DELTA)
    return RW._homog_rw_direct(df, treatment_col=T, outcome_col=Y, delta=DELTA, epsilon=epsilon, ate_all=ate_all,
                               k_walks=300, **kw)


def test_seed_gives_the_same_walks_as_a_seeded_rng():
    df = make_rule_df()
    for s in range(4):
        for eps in (2.0, 100.0):
            d1, d2 = {}, {}
            assert run(df, eps, rng=random.Random(s), details=d1) == run(df, eps, seed=s, details=d2)
            assert d1 == d2


def test_details_report_the_counterexample():
    df = make_rule_df()
    ate_all = calculate_ate_safe(df, T, Y, DELTA)
    d = {}
    passed, checked = run(df, 2.0, seed=1, details=d)
    assert not passed and d["checked"] == checked and 1 <= d["walks_done"] <= 300
    sub = d["breaking_subgroup"]
    assert isinstance(sub, dict) and sub and all(isinstance(v, str) for v in sub.values())
    mask = np.logical_and.reduce([df[k] == v for k, v in sub.items()])
    assert d["breaking_rows"] == int(mask.sum()) >= DELTA
    cate = calculate_ate_safe(df[mask], T, Y, DELTA)
    assert abs(cate - d["breaking_cate"]) < 1e-9 and abs(cate - ate_all) > 2.0


def test_details_when_the_rule_passes():
    d = {}
    passed, checked = run(make_rule_df(), 100.0, seed=1, details=d)
    assert passed and d["breaking_subgroup"] is None and d["walks_done"] == 300 and d["checked"] == checked


def test_details_keep_numeric_value_types():
    df = make_rule_df()
    df["a"] = df["a"].map({"a1": 1, "a2": 2, "a3": 3})
    d = {}
    run(df, 2.0, seed=1, details=d)
    if "a" in d["breaking_subgroup"]:
        assert isinstance(d["breaking_subgroup"]["a"], int)


def test_details_with_underscores_in_column_names_and_values():
    df = make_rule_df().rename(columns={"a": "personal_status", "b": "b_x_y"})
    df["personal_status"] = df["personal_status"].map({"a1": "x_1", "a2": "x_2", "a3": "x_3"})
    d = {}
    passed, _ = run(df, 2.0, seed=1, details=d)
    assert not passed
    for k, v in d["breaking_subgroup"].items():
        assert k in df.columns and (df[k] == v).any()


def test_explicit_settings_equal_the_config_defaults():
    df = make_rule_df()
    plain = run(df, 2.0, seed=5)
    explicit = run(df, 2.0, seed=5, confounders=CONFOUNDERS, min_arm_divisor=MIN_ARM_DELTA_DIVISOR,
                   binary_treatment_col=RW.BINARY_TREATMENT)
    assert plain == explicit


def test_calculate_ate_safe_uses_the_given_confounders_and_divisor():
    rng = np.random.default_rng(0)
    n = 4000
    z = rng.normal(0, 1, n)
    t = (rng.random(n) < 1 / (1 + np.exp(-2 * z))).astype(int)  # z confounds the treatment
    y = 2.0 * t + 3.0 * z + rng.normal(0, 1, n)
    df = pd.DataFrame({"z": z, T: t, Y: y})
    assert abs(calculate_ate_safe(df, T, Y, DELTA, confounders=["z"]) - 2.0) < 0.15
    assert abs(calculate_ate_safe(df, T, Y, DELTA, confounders=[]) - 2.0) > 1.0
    # min_arm_divisor: the arms (about 2,000 rows each) must have at least delta / divisor rows
    assert np.isfinite(calculate_ate_safe(df, T, Y, 1000, confounders=["z"], min_arm_divisor=1))
    assert np.isnan(calculate_ate_safe(df, T, Y, 1000, confounders=["z"], min_arm_divisor=0.2))


def test_public_function_matches_and_rejects_unknown_options():
    df = make_rule_df()
    ate_all = calculate_ate_safe(df, T, Y, DELTA)
    args = dict(treatment_col=T, outcome_col=Y, delta=DELTA, epsilon=2.0, ate_all=ate_all)
    assert RW.check_homogeneity_rw(df, seed=3, k_walks=300, **args) == run(df, 2.0, seed=3)
    try:
        RW.check_homogeneity_rw(df, seed=3, k_walk=300, **args)  # misspelled option
    except TypeError:
        pass
    else:
        raise AssertionError("an unknown option was accepted")


def test_logger_can_be_silenced():
    df = make_rule_df()
    log = logging.getLogger("homogeneity")
    out = io.StringIO()
    old = log.level
    try:
        log.setLevel(logging.WARNING)
        with contextlib.redirect_stdout(out):
            run(df, 100.0, seed=1)
        assert "Total checked" not in out.getvalue()
        log.setLevel(logging.INFO)
        with contextlib.redirect_stdout(out):
            run(df, 100.0, seed=1)
        assert "Total checked" in out.getvalue()
    finally:
        log.setLevel(old)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            t0 = time.time(); fn(); print(f"ok  {name} ({time.time()-t0:.1f}s)")
