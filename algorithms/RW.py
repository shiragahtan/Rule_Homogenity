from __future__ import annotations
import json
import random
import sys
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple, Set
import numpy as np
import pandas as pd
from mlxtend.frequent_patterns import apriori
from numpy.linalg import LinAlgError

# --- CONFIGURATION ---
CONFIG_PATH = Path(__file__).resolve().parent.parent / "configs" / "config.json"
with open(CONFIG_PATH, "r", encoding="utf-8") as fp:
    _CFG = json.load(fp)
BINARY_TREATMENT: str = _CFG["TREATMENT_COL"]
# How a walk is extended (see _homog_rw_direct). Default "weighted8" (instructor's decision): the original
# "top8" gave low-weight attributes probability 0, so violations that need them were never found.
# (8 = RW_OPTIONS "n_candidates", default 8)
#   "top8"            the 8 candidate predicates with the highest weights, greedy pick (original code)
#   "weighted8"       8 candidates drawn at random with probability proportional to their weight
#                     (every predicate has a chance > 0), then the same greedy pick
#   "weighted_single" one candidate drawn with probability proportional to its weight and added (article text)
RW_EXTENSION: str = _CFG.get("RW_EXTENSION", "weighted8")
sys.path.append(str(Path(__file__).resolve().parent.parent / "utils"))
from ATE_update import calculate_ate_safe  # noqa: E402
from homog_log import get_logger  # noqa: E402

_log = get_logger()  # "Breaking Subgroup" / "Total checked" lines; logging.getLogger("homogeneity") silences them


def _onehot_lookup(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, Tuple[str, str]]]:
    parts: List[pd.DataFrame] = []
    lookup: Dict[str, Tuple[str, str]] = {}
    for col in df.columns:
        dummies = pd.get_dummies(df[col].astype(str), prefix=col, dtype=bool)
        parts.append(dummies)
        # the value is what follows "<col>_" (splitting at the first "_" cut values of columns whose name has "_",
        # e.g. personal_status_single -> "status_single"; only the printed breaking subgroup showed it)
        lookup.update({c: (col, c[len(col) + 1:]) for c in dummies.columns})
    if not parts:  # no attribute left to mine: no predicates, so no subgroups
        return pd.DataFrame(index=df.index), lookup
    return pd.concat(parts, axis=1), lookup


def _homog_rw_direct(
        df: pd.DataFrame,
        *,
        treatment_col: str,
        outcome_col: str,
        delta: int,
        epsilon: float,
        ate_all: float,
        k_walks: int = 400,
        max_depth: int = 5,
        size_stop: float = 0.8,          # ← accepted, intentionally unused
        rng: Optional[random.Random] = None,
        attribute_weights: Optional[Dict[str, float]] = None,
        extension: Optional[str] = None,
        revisit: bool = False,
        arm_prefilter: bool = False,
        learned_weights: bool = False,
        learn_stats: Optional[Dict[str, List[float]]] = None,
        warm_start: bool = False,
        n_candidates: int = 8,
        seed: Optional[int] = None,
        details: Optional[Dict[str, object]] = None,
        confounders: Optional[List[str]] = None,
        min_arm_divisor: Optional[float] = None,
        binary_treatment_col: Optional[str] = None,
        **_: object,                     # ← swallow future params safely
) -> Tuple[bool, int]:
    # Options tested for the Stack Overflow misses (all off by default = the behavior used in the paper so far):
    #   revisit        a walk may pass through a subgroup an earlier walk already checked (its effect is taken
    #                  from the cache and not counted again); without it, every checked subgroup blocks all
    #                  later walks, so deep regions below a common prefix are reached at most once.
    #   arm_prefilter  candidate predicates must keep both treatment arms >= delta/MIN_ARM_DELTA_DIVISOR rows
    #                  (the size filter of the estimator) before they are drawn; without it the 8 drawn
    #                  candidates can all fail the size filter and the walk ends early.
    #   max_depth      the number of predicates a walk may add after its first one (default 5).
    #   learned_weights  weights learned during the check instead of the config's ATTRIBUTE_WEIGHTS (proposal
    #                  of Sean and the instructor): every predicate starts at 1/n (n = number of predicates);
    #                  each time a predicate is added to a walk, its weight becomes 1/n + the mean, over the
    #                  times it was added, of |change of the subgroup's effect| / epsilon. Predicates that
    #                  move the effect more are drawn more often (roots too). Independent of the other options.
    #   learn_stats    LEARNING MODE (used by experiments/learn_rw_weights.py, never in a check): a dict that
    #                  collects, per attribute, [sum, count] of |change of the effect| / epsilon each time a
    #                  predicate of that attribute is added to a walk (the root: change from the overall effect).
    #                  The walks do not stop at a violation. weights_from_stats() turns the dict into the frozen,
    #                  normalized per-dataset weights that a check then gets as attribute_weights.
    #   n_candidates   how many candidate predicates are looked at when a walk is extended (default 8; config
    #                  RW_OPTIONS "n_candidates"). "top8" takes the n_candidates highest weights, "weighted8" draws
    #                  n_candidates by weight; the one that moves the effect most is added.
    #   warm_start     with learned_weights: start from attribute_weights (e.g. the frozen per-dataset weights)
    #                  instead of 1/n, and keep adapting during the check (base weight + mean change).
    # For callers (all None by default = the behavior so far):
    #   seed           seeds the walks when no rng is given (rng=None and seed=None: not seeded, as before).
    #   details        a dict, filled with breaking_subgroup ({attribute: value} of the counterexample, None if the
    #                  rule passed), breaking_cate, breaking_rows, walks_done (walks started) and checked.
    #   confounders, min_arm_divisor   passed on to calculate_ate_safe (None = the config of HOMOGENEITY_DATASET).
    #   binary_treatment_col           the 0/1 treatment column to leave out of the predicates (None = the
    #                  config's TREATMENT_COL; treatment_col is always left out).

    if rng is None:
        rng = random.Random(seed)  # seed None: seeded from the system, as before
    extension = extension or RW_EXTENSION
    if extension not in ("top8", "weighted8", "weighted_single"):
        raise ValueError(f"unknown RW extension {extension!r}")
    if n_candidates < 1:
        raise ValueError(f"n_candidates must be >= 1, got {n_candidates}")

    # ------------------ SETUP ------------------
    excl = {treatment_col, binary_treatment_col or BINARY_TREATMENT, outcome_col}
    mining_df = df.drop(columns=[c for c in excl if c in df], errors="ignore")

    onehot, lookup = _onehot_lookup(mining_df)
    X = onehot.values
    Y = df[outcome_col].values
    T = df[treatment_col].values.astype(bool)
    _div = _CFG.get("MIN_ARM_DELTA_DIVISOR") if min_arm_divisor is None else min_arm_divisor
    min_arm = delta / _div if (arm_prefilter and delta and _div) else 0

    def cate_of(rows):
        return calculate_ate_safe(rows, treatment_col, outcome_col, delta,
                                  confounders=confounders, min_arm_divisor=min_arm_divisor)

    walks = 0
    if details is not None:
        details.update(breaking_subgroup=None, breaking_cate=None, breaking_rows=None, walks_done=0, checked=0)

    def subgroup_values(idxs):
        """{attribute: value} of a subgroup, with the column's own value types (the predicates hold strings)."""
        out = {}
        for i in sorted(idxs):
            attr, text = lookup[col_names[i]]
            col = mining_df[attr]
            v = col[col.astype(str) == text].iloc[0]
            out[attr] = v.item() if hasattr(v, "item") else v
        return out

    def broken(idxs, cate, mask):
        _log.info(f"Breaking Subgroup: "
                  f"{ {lookup[col_names[i]][0]: lookup[col_names[i]][1] for i in idxs} }")
        if details is not None:
            details.update(breaking_subgroup=subgroup_values(idxs), breaking_cate=float(cate),
                           breaking_rows=int(mask.sum()), walks_done=walks, checked=checked)
        return False, checked

    def arms_ok(m):
        if not min_arm:
            return True
        nt = int((m & T).sum())
        return nt >= min_arm and int(m.sum()) - nt >= min_arm
    col_names = list(onehot.columns)
    n_features = len(col_names)

    # ------------------ WEIGHTS (NO COMPRESSION) ------------------
    attr_w = attribute_weights or {}
    col_weights = np.array([
        attr_w.get(lookup[c][0], 1.0) for c in col_names
    ], dtype=float)
    if learned_weights:
        # same scale as the uniform start (sums to 1 over the predicates)
        base_weights = col_weights / col_weights.sum() if warm_start and col_weights.sum() > 0 \
            else np.full(n_features, 1.0 / max(n_features, 1))
        col_weights = base_weights.copy()
        change_sum = np.zeros(n_features)
        change_cnt = np.zeros(n_features)

    # ------------------ ROOT SCORING (RISK-BASED) ------------------
    root_scores = []
    root_indices = []
    root_diffs = []

    def learn(i, change):
        if learn_stats is not None and change is not None and np.isfinite(change) and epsilon:
            st = learn_stats.setdefault(lookup[col_names[i]][0], [0.0, 0])
            st[0] += abs(change) / epsilon
            st[1] += 1

    for i in range(n_features):
        mask = X[:, i]
        if mask.sum() < delta or not arms_ok(mask):
            continue

        try:
            sub_df = df[mask]
            cate = cate_of(sub_df)
            if not np.isfinite(cate):
                continue  # skip NaN/Inf
            diff = abs(cate - ate_all)
        except LinAlgError:
            continue

        score = col_weights[i] * (1.0 + diff * 10.0)
        if not np.isfinite(score):
            continue  # skip NaN/Inf
        if score <= 0.0:
            continue  # skip zero-weight

        root_scores.append(score)
        root_indices.append(i)
        root_diffs.append(diff)

    if not root_indices:
        return True, 0  # nothing valid to explore (details: no walk, nothing checked)

    root_scores = np.array(root_scores, dtype=float)
    root_probs = root_scores / np.sum(root_scores)  # guaranteed finite now

    # ------------------ SEARCH ------------------
    visited: Set[frozenset] = set()
    cate_cache: Dict[frozenset, float] = {}
    # the predicates that can extend a subgroup depend only on the subgroup, so they are computed once per subgroup
    # (walks pass through the same subgroups many times, above all with revisit; the results do not change)
    cand_cache: Dict[frozenset, List[int]] = {}
    checked = 0

    def eval_subset(mask, idxs):
        nonlocal checked
        key = frozenset(idxs)
        if key in visited:
            return cate_cache.get(key) if revisit else None
        visited.add(key)
        checked += 1

        if key in cate_cache:
            return cate_cache[key]

        try:
            val = cate_of(df[mask])
            cate_cache[key] = val
            return val
        except LinAlgError:
            return None

    # ------------------ WALKS ------------------
    chosen_roots = rng.choices(range(len(root_indices)), weights=root_probs, k=k_walks)
    root_diffs = np.array(root_diffs, dtype=float)

    for r in chosen_roots:
        walks += 1
        if learned_weights:  # the root is drawn with the weights learned so far
            r = rng.choices(range(len(root_indices)),
                            weights=col_weights[root_indices] * (1.0 + root_diffs * 10.0))[0]
        start_idx = root_indices[r]
        mask = X[:, start_idx]
        idxs = {start_idx}
        attrs_used = {lookup[col_names[start_idx]][0]}

        cate = eval_subset(mask, idxs)
        cur_cate = cate if cate is not None else cate_cache.get(frozenset(idxs))
        if cur_cate is not None:
            learn(start_idx, cur_cate - ate_all)
        if learn_stats is None and cate is not None and abs(cate - ate_all) > epsilon:
            return broken(idxs, cate, mask)

        # ---------- GREEDY EXPANSION ----------
        for _ in range(max_depth):
            ckey = frozenset(idxs)
            candidates = cand_cache.get(ckey)
            if candidates is None:
                candidates = []
                for i in range(n_features):
                    if i in idxs:
                        continue
                    attr = lookup[col_names[i]][0]
                    if attr in attrs_used:
                        continue

                    new_mask = mask & X[:, i]
                    if new_mask.sum() < delta or not arms_ok(new_mask):
                        continue

                    candidates.append(i)
                cand_cache[ckey] = candidates

            if not candidates:
                break

            if extension == "top8":
                # evaluate top-K only (huge speedup)
                candidates = sorted(
                    candidates,
                    key=lambda i: col_weights[i],
                    reverse=True
                )[:n_candidates]
            else:
                # weighted sampling without replacement (Efraimidis-Spirakis keys u^(1/w)):
                # every candidate with a positive weight can be drawn
                n_draw = 1 if extension == "weighted_single" else n_candidates
                pos = [i for i in candidates if col_weights[i] > 0]
                # log form of the key u^(1/w) (same order, no underflow for small learned weights)
                candidates = sorted(pos, key=lambda i: np.log(rng.random() or 1e-300) / col_weights[i],
                                    reverse=True)[:n_draw]

            best_gain = 0.0
            best_i = None
            best_mask = None
            best_cate = None

            for i in candidates:
                new_mask = mask & X[:, i]
                cate_new = eval_subset(new_mask, idxs | {i})
                if cate_new is None:
                    continue

                gain = abs(cate_new - ate_all)
                if gain > best_gain:
                    best_gain = gain
                    best_i = i
                    best_mask = new_mask
                    best_cate = cate_new

            if best_i is None:
                break

            # commit step
            if learned_weights and cur_cate is not None and np.isfinite(cur_cate) and epsilon:
                change_sum[best_i] += abs(best_cate - cur_cate) / epsilon
                change_cnt[best_i] += 1
                col_weights[best_i] = base_weights[best_i] + change_sum[best_i] / change_cnt[best_i]
            if cur_cate is not None:
                learn(best_i, best_cate - cur_cate)
            cur_cate = best_cate
            mask = best_mask
            idxs.add(best_i)
            attrs_used.add(lookup[col_names[best_i]][0])

            if learn_stats is None and best_gain > epsilon:
                return broken(idxs, best_cate, mask)

    _log.info(f"Total checked: {checked}")
    if details is not None:
        details.update(walks_done=walks, checked=checked)
    return True, checked


_RW_OPTIONS = {"k_walks", "max_depth", "attribute_weights", "extension", "revisit", "arm_prefilter",
               "learned_weights", "warm_start", "n_candidates"}


def check_homogeneity_rw(
        df: pd.DataFrame,
        *,
        treatment_col: str,
        outcome_col: str,
        delta: int,
        epsilon: float,
        ate_all: float,
        seed: Optional[int] = None,
        rng: Optional[random.Random] = None,
        details: Optional[Dict[str, object]] = None,
        confounders: Optional[List[str]] = None,
        min_arm_divisor: Optional[float] = None,
        binary_treatment_col: Optional[str] = None,
        **options: object,
) -> Tuple[bool, int]:
    """The random-walk homogeneity check of one rule's population: (passed, subgroups checked).

    df: the rule's rows, with the 0/1 treatment_col and outcome_col; every other column is an attribute that the
    subgroup predicates use. ate_all: the rule's overall effect. passed=False means a subgroup with >= delta rows was
    found whose effect is more than epsilon away from ate_all (see `details`).
    options (all optional; RW.rw_settings(dataset, ds_config, config) gives the ones of the paper's experiments):
    k_walks (default 2000), max_depth, attribute_weights, extension, revisit, arm_prefilter, learned_weights,
    warm_start, n_candidates. seed / rng / details / confounders / min_arm_divisor / binary_treatment_col: as in
    _homog_rw_direct. An unknown option name raises TypeError (it would be ignored silently otherwise).
    """
    unknown = set(options) - _RW_OPTIONS
    if unknown:
        raise TypeError(f"unknown RW options: {sorted(unknown)} (known: {sorted(_RW_OPTIONS)})")
    options.setdefault("k_walks", 2000)  # article default (Parameter Rationale, section 6.1)
    return _homog_rw_direct(df, treatment_col=treatment_col, outcome_col=outcome_col, delta=delta, epsilon=epsilon,
                            ate_all=ate_all, seed=seed, rng=rng, details=details, confounders=confounders,
                            min_arm_divisor=min_arm_divisor, binary_treatment_col=binary_treatment_col, **options)


def rw_settings(dataset: str, ds_config: dict, cfg: dict) -> Dict[str, object]:
    """The RW keyword arguments of the experiments. Default: the config's ATTRIBUTE_WEIGHTS and the paper's RW.
    With "RW_OPTIONS" in the config (e.g. {"weights": "learned", "arm_prefilter": true, "revisit": true,
    "max_depth": 10}), "weights": "learned" uses the frozen per-dataset weights of
    configs/rw_learned_weights_<dataset>.json (experiments/learn_rw_weights.py); the other keys go to RW as options."""
    opts = dict(cfg.get("RW_OPTIONS") or {})
    weights = ds_config.get("ATTRIBUTE_WEIGHTS", {})
    if opts.pop("weights", None) == "learned":
        path = Path(__file__).resolve().parent.parent / "configs" / f"rw_learned_weights_{dataset}.json"
        with open(path, encoding="utf-8") as f:
            weights = json.load(f)["weights"]
    return dict(opts, attribute_weights=weights)


def weights_from_stats(stats: Dict[str, List[float]], attributes: List[str]) -> Dict[str, float]:
    """Frozen per-dataset attribute weights from the learning walks: weight = 1/n + mean(|effect change| / epsilon)
    over the times the attribute was added (0 if never added), normalized to sum to 1. The 1/n floor keeps every
    attribute drawable."""
    n = len(attributes)
    raw = {a: 1.0 / n + (stats[a][0] / stats[a][1] if a in stats and stats[a][1] else 0.0) for a in attributes}
    total = sum(raw.values())
    return {a: w / total for a, w in sorted(raw.items(), key=lambda kv: -kv[1])}



def calc_utility_for_subgroups(
        mode: int,
        algorithm: Callable,
        df: pd.DataFrame,
        treatment_col: str,
        delta: int,
        epsilon: float,
        *,
        outcome_col: Optional[str] = None,
        tgtO: Optional[str] = None,
        utility_all: Optional[float] = None,
        k_walks: int = 2000,  # article default (Parameter Rationale, section 6.1)
        size_stop: float = 0.8,
        rng: Optional[random.Random] = None,
        attribute_weights: Optional[Dict[str, float]] = None,
        **kwargs: object,
) -> Tuple[bool, int]:
    outcome_col = outcome_col or tgtO
    if outcome_col is None: raise ValueError("Need outcome_col")
    if utility_all is None: raise ValueError("Need utility_all for RW")
    if mode != 1:
        return _homog_rw_direct(
            df,
            treatment_col=treatment_col,
            outcome_col=outcome_col,
            delta=delta,
            epsilon=epsilon,
            ate_all=utility_all,
            k_walks=k_walks,
            size_stop=size_stop,
            rng=rng,
            attribute_weights=attribute_weights,
            extension=kwargs.get("extension"),
            revisit=bool(kwargs.get("revisit", False)),
            arm_prefilter=bool(kwargs.get("arm_prefilter", False)),
            learned_weights=bool(kwargs.get("learned_weights", False)),
            learn_stats=kwargs.get("learn_stats"),
            warm_start=bool(kwargs.get("warm_start", False)),
            n_candidates=int(kwargs.get("n_candidates", 8)),
            seed=kwargs.get("seed"),
            details=kwargs.get("details"),
            confounders=kwargs.get("confounders"),
            min_arm_divisor=kwargs.get("min_arm_divisor"),
            binary_treatment_col=kwargs.get("binary_treatment_col"),
            **({"max_depth": int(kwargs["max_depth"])} if kwargs.get("max_depth") else {}),
        )
    return [], 0