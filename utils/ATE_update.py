import json
import os
import re
from collections import Counter
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
from scipy import linalg as scipy_linalg
from preprocessing import as_numeric
from homog_log import get_logger
from linear_model_unlearning import CertifiableUnlearningLogisticRegression, BaseLinearRegression
from sklearn.linear_model import LogisticRegression
from dowhy import CausalModel

# ---------------------------------------------------------
# 1. LOAD CONFIG (treatment column + the dataset's confounders)
# ---------------------------------------------------------
_CONFIG_PATH = Path(__file__).resolve().parent.parent / 'configs' / 'config.json'


def sanitize_column_name(name):
    """Same renaming the runners apply to the dataframe columns."""
    return re.sub(r'[,:\[\]\{\}"]', '_', name)


with open(_CONFIG_PATH, 'r') as f:
    config = json.load(f)

TREATMENT_COL = config.get('TREATMENT_COL', 'TempTreatment')
# A script that is given the dataset on its command line sets HOMOGENEITY_DATASET before importing this
# module, so the confounders always belong to the dataset actually analysed (not to CHOSEN_DATASET).
CHOSEN_DS = os.environ.get('HOMOGENEITY_DATASET') or config['CHOSEN_DATASET']
_ds_config = config['DATASETS'][CHOSEN_DS]

# Confounders are a fixed parameter of the algorithm: the dataset's IMMUTABLE_ATTRIBUTES are passed to
# DoWhy as `common_causes` in every call (instructor). CONFOUNDERS may override them in the config.
CONFOUNDERS = [sanitize_column_name(c) for c in
               _ds_config.get('CONFOUNDERS', _ds_config.get('IMMUTABLE_ATTRIBUTES', []))]
# A subgroup's effect is computed only if its treated rows AND its control rows are each at least
# delta / MIN_ARM_DELTA_DIVISOR (instructor: delta / 10; she chose this over "10% of the subgroup",
# which is never weaker because a subgroup has at least delta rows), so that subgroups with a tiny
# treatment arm (outliers) are ignored. Applies to subgroups, not to the overall effect of a rule's
# population (the reference value). 0 or null = no requirement.
MIN_ARM_DELTA_DIVISOR = config.get('MIN_ARM_DELTA_DIVISOR', 10)
# These module values are the defaults; calculate_ate_safe, estimate_cate and the RW also take the confounders and
# the divisor as arguments, so a caller does not depend on HOMOGENEITY_DATASET or the config's CHOSEN_DATASET.
_log = get_logger()
_log.info(f"🔹 Confounders for {CHOSEN_DS}: {CONFOUNDERS} | each treatment arm >= delta/{MIN_ARM_DELTA_DIVISOR} rows")


# ---------------------------------------------------------
# 2. CATE FUNCTION (DoWhy backdoor.linear_regression)
# ---------------------------------------------------------
class EstimationError(Exception):
    """The effect cannot be computed for this data. `reason` is a short category for the skip summary."""

    def __init__(self, reason, message):
        super().__init__(message)
        self.reason = reason


def get_adjustment_columns(df, treatment_col, outcome_col, confounders=None):
    """
    The single place that decides which columns the regression adjusts for: the configured
    confounders, minus the names that are not columns of this data (a rule's condition and
    treatment columns are removed from it, and DoWhy raises an error on a missing column).
    Columns that are constant in these rows are dropped as well (Sean, Dec 2026): a constant column
    duplicates the intercept, so the regression is rank-deficient and the pseudo-inverse made the
    treatment coefficient vary between processes (Stack Overflow, constant GDP: 5,301.78 vs 5,436.81
    for the same input). Dropping it gives the same effect in exact arithmetic, without the noise.
    The same rule is applied to the rule population and to every subgroup.
    """
    confounders = CONFOUNDERS if confounders is None else confounders
    return [c for c in confounders if c in df.columns and c not in (treatment_col, outcome_col)
            and df[c].nunique(dropna=False) > 1]


# Relative size below which a column of the adjustment design counts as a linear combination of the others
# (diagonal of the pivoted QR of the centred, unit-norm columns). Exact duplicates give ~1e-15; a genuine column
# that differs from the others in a single row of n gives about 1/sqrt(n) (>= 2e-3 here).
RANK_TOL = 1e-10


def _independent_design(df, treatment_col, adjustment):
    """
    The numeric adjustment columns of the regression, all linearly independent (with the intercept): text columns
    one-hot encoded with one value as the baseline (what DoWhy does with text), then a pivoted QR keeps a largest
    independent subset. Confounders can duplicate each other exactly once they are one-hot encoded (Stack Overflow:
    each Country has one GDP group, so the GDP columns are sums of Country columns; German: gender is fixed by
    personal_status); the regression is then rank-deficient, and the pseudo-inverse occasionally returned a slightly
    different treatment effect for the same input (up to 0.2% in a test, depending on the process). Dropping the
    duplicated columns spans the same space, so the effect is unchanged in exact arithmetic and now reproducible.
    Returns (kept columns as a DataFrame, centred projection basis for the identifiability check).
    """
    n = len(df)
    if not adjustment:
        return pd.DataFrame(index=df.index), np.zeros((n, 0))
    X = as_numeric(df, adjustment, drop_first=True)
    A = X.to_numpy(dtype=float)
    A = A - A.mean(axis=0)  # centring = working modulo the intercept, which the regression always contains
    norms = np.linalg.norm(A, axis=0)
    usable = norms > 0
    if not usable.any():
        return X.iloc[:, []], np.zeros((n, 0))
    A = A[:, usable] / norms[usable]
    q, r, piv = scipy_linalg.qr(A, mode="economic", pivoting=True)
    d = np.abs(np.diag(r))
    rank = int((d > d[0] * RANK_TOL).sum()) if len(d) and d[0] > 0 else 0
    cols = np.flatnonzero(usable)[np.sort(piv[:rank])]
    return X.iloc[:, cols], q[:, :rank]


def _check_estimable(df, treatment_col, outcome_col, adjustment, min_arm=0):
    """Raise EstimationError when the treatment effect is not identifiable from this data; else return the
    independent adjustment columns to give to the regression (see _independent_design)."""
    n = len(df)
    if df[treatment_col].nunique() < 2:
        raise EstimationError("single_arm", f"only one treatment arm among {n} rows")
    arm_sizes = df[treatment_col].value_counts()
    if arm_sizes.min() < min_arm:
        raise EstimationError("too_few_in_arm", f"smallest treatment arm has {arm_sizes.min()} of {n} rows (< {min_arm:g})")
    X, basis = _independent_design(df, treatment_col, adjustment)
    t = df[treatment_col].to_numpy(dtype=float)
    t = t - t.mean()
    resid = t - basis @ (basis.T @ t) if basis.shape[1] else t
    if np.linalg.norm(resid) <= RANK_TOL * np.linalg.norm(t):
        raise EstimationError("treatment_not_identifiable",
                              f"treatment is a linear combination of the adjustment columns in {n} rows")
    terms = X.shape[1] + 2  # intercept + kept adjustment columns + treatment
    if n <= terms:
        raise EstimationError("too_few_rows", f"{n} rows for {terms} regression terms")
    return X


def _run_dowhy(df, treatment_col, outcome_col, confounders, min_arm, want_p):
    adjustment = get_adjustment_columns(df, treatment_col, outcome_col, confounders)
    X = _check_estimable(df, treatment_col, outcome_col, adjustment, min_arm)
    # DoWhy gets the independent numeric columns (plain names: one-hot names can contain "<" or "[")
    names = [f"_adj{i}" for i in range(X.shape[1])]
    data = pd.DataFrame(X.to_numpy(dtype=float), columns=names, index=df.index)
    data[treatment_col] = df[treatment_col].to_numpy()
    data[outcome_col] = df[outcome_col].to_numpy()
    try:
        model = CausalModel(
            data=data,
            treatment=treatment_col,
            outcome=outcome_col,
            common_causes=names or None,
        )
        # "maximal-adjustment" = adjust for all the columns given as common causes. DoWhy's default
        # search enumerates candidate adjustment sets (~9 s per call on 18 columns, 0.02 s here);
        # the estimate is identical.
        estimand = model.identify_effect(method_name="maximal-adjustment", proceed_when_unidentifiable=True)
        estimate = model.estimate_effect(
            estimand,
            method_name="backdoor.linear_regression",
            control_value=0,
            treatment_value=1,
            target_units="ate",
            test_significance=want_p,
        )
        value = float(estimate.value)
        p_value = float(np.ravel(estimate.test_stat_significance()["p_value"])[0]) if want_p else None
    except Exception as e:
        raise EstimationError("dowhy_error", f"DoWhy failed on {len(df)} rows: {e}") from e
    if not np.isfinite(value) or (want_p and not np.isfinite(p_value)):
        raise EstimationError("non_finite", f"DoWhy returned a non-finite estimate ({value}) or p-value ({p_value}) on {len(df)} rows")
    return value, p_value


def estimate_cate(df, treatment_col, outcome_col, confounders=None, min_arm=0):
    """
    CATE of treatment_col (0/1) on outcome_col for the given rows, using DoWhy
    CausalModel.estimate_effect with method "backdoor.linear_regression", adjusting for the
    configured confounders (`common_causes`; no effect modifiers).

    Uses every row it is given: no trimming, no effect caps, no dropping of rows. The input is
    assumed to be null-free (see preprocessing.clean_dataset). Raises EstimationError when the effect
    cannot be computed or when a treatment arm has fewer than `min_arm` rows.
    """
    return _run_dowhy(df, treatment_col, outcome_col, confounders, min_arm, want_p=False)[0]


def estimate_cate_with_p(df, treatment_col, outcome_col, confounders=None, min_arm=0):
    """(CATE, DoWhy p-value of the effect) - same as estimate_cate; the p-value is for analysis only
    (the instructor decided against filtering subgroups by it)."""
    return _run_dowhy(df, treatment_col, outcome_col, confounders, min_arm, want_p=True)


_skip_counts = Counter()


def get_skip_summary():
    """{reason: number of effect computations skipped so far}."""
    return dict(_skip_counts)


def calculate_ate_safe(df, treatment_col, outcome_col, delta=None, confounders=None, min_arm_divisor=None):
    """
    Used by all algorithms: returns the CATE, or NaN when it cannot be computed or is unreliable.
    Per the instructor, such a subgroup is ignored: it is not a counterexample to homogeneity. It is
    ignored when
      * a treatment arm is missing or the effect is not identifiable, or DoWhy fails, or
      * the treated or the control rows are fewer than delta / MIN_ARM_DELTA_DIVISOR. This applies
        to subgroups AND to the overall effect of a rule's population: a rule whose own population
        fails it cannot be evaluated (the callers skip it, never report it as homogeneous).
    confounders / min_arm_divisor: None = the module's values (the config of the dataset in HOMOGENEITY_DATASET).
    Every skip is counted (see get_skip_summary) and the first one of each reason is logged as a warning.
    """
    divisor = MIN_ARM_DELTA_DIVISOR if min_arm_divisor is None else min_arm_divisor
    min_arm = delta / divisor if (delta and divisor) else 0
    try:
        return estimate_cate(df, treatment_col, outcome_col, confounders=confounders, min_arm=min_arm)
    except EstimationError as e:
        if _skip_counts[e.reason] == 0:
            _log.warning(f"⚠️ CATE skipped ({e.reason}): {e}  [further '{e.reason}' skips are counted, not printed]")
        _skip_counts[e.reason] += 1
        return np.nan


# ---------------------------------------------------------
# 3. ROBUST LINEAR CLASS (Handles Tier 3 Fallback)
# ---------------------------------------------------------
class ATEUpdateLinear:
    def __init__(self, X, T, Y, find_confounders=False):
        # Handle Tier 3 Fallback (Empty Features) safely
        if isinstance(X, list) or (isinstance(X, pd.DataFrame) and X.empty):
            self.X = pd.DataFrame()
            self.n_features = 0
            # Explicit design matrix: Intercept + Treatment only
            intercept = pd.Series(1, index=range(len(T)), name='intercept')
            # Reset indices for safe concat
            T_series = T.copy() if isinstance(T, pd.Series) else pd.Series(T)
            T_series.index = range(len(T))
            
            self.design_matrix = pd.concat([intercept, T_series], axis=1)
            self.design_matrix.columns = ['intercept', 'treatment']
            self.X_matrix = self.design_matrix.values
        else:
            # Standard Case (Tier 1 & 2)
            self.X = X.copy() if isinstance(X, pd.DataFrame) else pd.DataFrame(X, columns=[f"X{i}" for i in range(X.shape[1])])
            self.n_features = self.X.shape[1]
            self.T = T.copy() if isinstance(T, pd.Series) else pd.Series(T, index=self.X.index)
            # Design Matrix Construction
            intercept = pd.Series(1, index=self.X.index, name='intercept')
            self.design_matrix = pd.concat([intercept, self.T, self.X], axis=1)
            self.design_matrix.columns = ['intercept', 'treatment'] + [str(c) for c in self.X.columns]
            self.X_matrix = self.design_matrix.values

        self.Y = Y.copy() if isinstance(Y, pd.Series) else pd.Series(Y, index=range(len(Y)))
        self.Y_matrix = self.Y.values.reshape(-1, 1)
        self.n_samples = self.X_matrix.shape[0]
        
        # Run Regression
        self.original_model = BaseLinearRegression(self.X_matrix, self.Y_matrix)
        self.original_ate = float(self.original_model.beta[1].item())

    def get_original_ate(self):
        return self.original_ate

    def calculate_p_value(self):
        """
        Calculate p-value for treatment effect using standard OLS inference.
        """
        try:
            y_pred = self.X_matrix @ self.original_model.beta
            residuals = self.Y_matrix - y_pred
            rss = np.sum(residuals ** 2)
            
            # Note: n_features here comes from X shape. 
            # In Tier 3, X is empty, n_features=0. 
            # But X_matrix has 2 cols (Intercept, Treatment).
            # So actual degrees of freedom used is 2 + n_features.
            df_resid = self.n_samples - (self.design_matrix.shape[1])
            
            if df_resid < 3:
                return 1.0
                
            mse = rss / df_resid
            
            if hasattr(self.original_model, 'XTX_inv'):
                xtx_inv = self.original_model.XTX_inv
            else:
                return 1.0 
            
            var_beta = mse * np.diag(xtx_inv)
            var_beta = np.clip(var_beta, 0, None)
            
            with np.errstate(invalid='ignore'):
                se_beta = np.sqrt(var_beta)
            
            se_beta = np.where((se_beta < 1e-10) | ~np.isfinite(se_beta), np.inf, se_beta)
            t_stat = self.original_model.beta.flatten() / se_beta
            p_values = 2 * (1 - stats.t.cdf(np.abs(t_stat), df_resid))
            
            return p_values[1] 
        except Exception:
            return 1.0

    def get_ate_difference(self, removed_indices, approx=False, update=True):
        if not removed_indices:
            return 0.0
        
        current_ate = self.original_ate
        
        if isinstance(removed_indices, int):
            removed_indices = [removed_indices]
        
        # Handle index alignment if Tier 3 reset indices
        # We assume removed_indices correspond to positions in X_matrix/Y_matrix
        X_remove = self.X_matrix[removed_indices]
        Y_remove = self.Y_matrix[removed_indices]
        
        if approx:
            XTX_inv_updated = self.original_model.neumann_update(X_remove)
        else:
            XTX_inv_updated = self.original_model.woodbury_update(X_remove)
        beta_updated = XTX_inv_updated @ (self.X_matrix.T @ self.Y_matrix - X_remove.T @ Y_remove)
        
        new_ate = float(beta_updated[1].item())
        if update:
            self.original_model.XTX_inv = XTX_inv_updated
            self.original_model.beta = beta_updated
            self.original_ate = new_ate
            
            # Update internal matrices is tricky with numpy array indices.
            # Simplified: we just update the model stats since that's what matters for ATE.
            # Re-slicing self.X/self.Y for Tier 3 logic is complex, usually not needed for simple removal.
        
        return new_ate - current_ate

    def calculate_updated_ATE(self, removed_indices, approx=False):
        if not removed_indices:
            return self.original_ate
        self.get_ate_difference(removed_indices, approx=approx, update=True)
        return self.original_ate


class ATEUpdateLogistic:
    def __init__(self, X, T, Y, lambda_reg=0.1, max_iter=1000):
        # Store the original dataset
        self.X = X.copy() if isinstance(X, pd.DataFrame) else pd.DataFrame(X, columns=[f"X{i}" for i in range(X.shape[1])])
        self.T = T.copy() if isinstance(T, pd.Series) else pd.Series(T)
        self.Y = Y.copy() if isinstance(Y, pd.Series) else pd.Series(Y)
        
        # Model parameters
        self.lambda_reg = lambda_reg
        self.max_iter = max_iter
        
        # Initialize and train the original model
        self.original_model = CertifiableUnlearningLogisticRegression(lambda_reg=lambda_reg, max_iter=max_iter)
        self.original_model.fit(self.X.values, self.T.values)
        
        # Compute the original ATE
        self.original_ate = self._compute_ate_ipw_unlearning(self.T, self.Y, self.X, model=self.original_model)
        
        # Store all available indices
        self.available_indices = list(range(len(self.X)))
    
    def _compute_ate_ipw_unlearning(self, T, Y, X, model=None, removed_index=None):
        if model is None:
            model = CertifiableUnlearningLogisticRegression(lambda_reg=self.lambda_reg, max_iter=self.max_iter)
            model.fit(X.values, T.values)
        elif removed_index is not None:
            if isinstance(removed_index, int):
                removed_index = [removed_index]
            X_remove = X.iloc[removed_index].values
            T_remove = T.iloc[removed_index].values
            
            keep_indices = [i for i in range(len(X)) if i not in removed_index]
            X_keep = X.iloc[keep_indices].values
            T_keep = T.iloc[keep_indices].values

            model.fit_incremental_mini_batch(
                X_keep, T_keep, X_remove, T_remove, sigma=0, batch_size=len(X_remove)
            )
        
        propensity_scores = []
        for i in range(len(X)):
            prob = model.sigmoid(X.iloc[i:i+1].values @ model.theta)
            propensity_scores.append(prob[0])
        propensity_scores = np.array(propensity_scores)
        
        if removed_index is not None:
            if isinstance(removed_index, int):
                removed_index = [removed_index]
            include_mask = np.array([i not in removed_index for i in range(len(X))])
            T_filtered = T[include_mask]
            Y_filtered = Y[include_mask]
            ps_filtered = propensity_scores[include_mask]
            
            treated_mask = (T_filtered == 1)
            control_mask = (T_filtered == 0)
            
            weighted_sum_treated = np.sum(Y_filtered[treated_mask] / ps_filtered[treated_mask])
            weight_total_treated = np.sum(1 / ps_filtered[treated_mask])
            weighted_mean_treated = weighted_sum_treated / weight_total_treated
    
            weighted_sum_control = np.sum(Y_filtered[control_mask] / (1 - ps_filtered[control_mask]))
            weight_total_control = np.sum(1 / (1 - ps_filtered[control_mask]))
            weighted_mean_control = weighted_sum_control / weight_total_control
        else:
            treated_mask = (T == 1)
            control_mask = (T == 0)
            
            weighted_sum_treated = np.sum(Y[treated_mask] / propensity_scores[treated_mask])
            weight_total_treated = np.sum(1 / propensity_scores[treated_mask])
            weighted_mean_treated = weighted_sum_treated / weight_total_treated
    
            weighted_sum_control = np.sum(Y[control_mask] / (1 - propensity_scores[control_mask]))
            weight_total_control = np.sum(1 / (1 - propensity_scores[control_mask]))
            weighted_mean_control = weighted_sum_control / weight_total_control

        return weighted_mean_treated - weighted_mean_control
    
    def get_ate_difference(self, removed_indices, method='unlearning'):
        if not removed_indices:
            return 0.0
        current_ate = self.original_ate
        
        if isinstance(removed_indices, int):
            removed_indices = [removed_indices]
        
        if method == 'unlearning':
            X_remove = self.X.iloc[removed_indices].values
            T_remove = self.T.iloc[removed_indices].values
            
            keep_indices = [i for i in range(len(self.X)) if i not in removed_indices]
            X_keep = self.X.iloc[keep_indices].values
            T_keep = self.T.iloc[keep_indices].values
            
            self.original_model.fit_incremental_mini_batch(
                X_keep, T_keep, X_remove, T_remove, sigma=0, batch_size=len(X_remove)
            )
        
        elif method == 'retrain':
            keep_indices = [i for i in range(len(self.X)) if i not in removed_indices]
            X_keep = self.X.iloc[keep_indices].values
            T_keep = self.T.iloc[keep_indices].values
            
            self.original_model = CertifiableUnlearningLogisticRegression(lambda_reg=self.lambda_reg, max_iter=self.max_iter)
            self.original_model.fit(X_keep, T_keep)
        
        else:
            raise ValueError("Method must be either 'unlearning' or 'retrain'")
        
        keep_indices = [i for i in range(len(self.X)) if i not in removed_indices]
        self.X = self.X.iloc[keep_indices]
        self.T = self.T.iloc[keep_indices]
        self.Y = self.Y.iloc[keep_indices]
        
        self.available_indices = [idx for i, idx in enumerate(self.available_indices) if i not in removed_indices]
        self.original_ate = self._compute_ate_ipw_unlearning(self.T, self.Y, self.X, model=self.original_model)
        
        return self.original_ate - current_ate

    def get_original_ate(self):
        return self.original_ate

    def calculate_updated_ate(self, removed_indices, method='unlearning'):
        old_ate = self.original_ate
        self.get_ate_difference(removed_indices, method=method)
        return self.original_ate
    
    def _identify_confounders(self):
        try:
            import dowhy
            from dowhy import CausalModel
            import warnings
            warnings.filterwarnings('ignore')
            
            data = self.X.copy()
            data['treatment'] = self.T.values
            data['outcome'] = self.Y.values
            
            feature_names = self.X.columns.tolist()
            edges = []
            for feat in feature_names:
                edges.append(f"{feat} -> treatment")
                edges.append(f"{feat} -> outcome")
            edges.append("treatment -> outcome")
            
            graph = "digraph {" + "; ".join(edges) + "}"
            
            model = CausalModel(
                data=data,
                treatment='treatment',
                outcome='outcome',
                graph=graph,
                approach="backdoor"
            )
            
            identified_estimand = model.identify_effect(proceed_when_unidentifiable=True)
            
            if hasattr(identified_estimand, 'backdoor_variables') and identified_estimand.backdoor_variables:
                return identified_estimand.backdoor_variables
            else:
                return self.X.columns.tolist()
                
        except ImportError:
            print("DoWhy not installed. Using all variables as potential confounders.")
            return self.X.columns.tolist()
        except Exception as e:
            print(f"Error in confounder identification: {e}. Using all variables.")
            return self.X.columns.tolist()