import pandas as pd


def as_numeric(df, columns=None, drop_first=False):
    """
    A numeric copy of `columns` for code that needs numbers (the rank check of the estimator, Causal
    Forest, WTE): text (category) columns become one yes/no column per value (one-hot), numeric and
    boolean columns stay as they are (booleans as 0/1). The data itself keeps the text values: per the
    instructor (Dec 2026) category values are never replaced by made-up numbers, because a regression
    would read such numbers as amounts (car = 1, TV = 2 would make TV "twice" car). DoWhy one-hot
    encodes text common causes by itself; drop_first=True mirrors that (one value per column is the
    baseline), which a regression with an intercept needs.
    """
    columns = list(df.columns) if columns is None else list(columns)
    x = df[columns]
    text = [c for c in columns if x[c].dtype == object or str(x[c].dtype) == "category"]
    out = pd.get_dummies(x, columns=text, drop_first=drop_first, dtype=float) if text else x.copy()
    for c in out.select_dtypes(include=["bool"]).columns:
        out[c] = out[c].astype(int)
    return out.astype(float)


def clean_dataset(df, outcome_col=None):
    """
    Prepare a raw dataset for the algorithms. Call it ONCE, right after reading the CSV and
    before any rule selection, subgroup search or sampling.

    The algorithms assume the input has no missing values (otherwise the ATE is undefined),
    so every row with a null in any column is removed here and never again downstream.

    1. Drop the "Unnamed: ..." index columns left by to_csv.
    2. Drop rows containing the literal "UNKNOWN" (the datasets' missing-value sentinel).
    3. Convert the outcome column to numeric. Done BEFORE the null removal so a value that
       cannot be parsed is removed here instead of becoming a NaN inside a subgroup later.
    4. Drop every row that contains a null.
    """
    n_start = len(df)
    df = df.loc[:, ~df.columns.str.startswith('Unnamed')]

    df = df[~df.isin(["UNKNOWN"]).any(axis=1)]
    n_unknown = n_start - len(df)

    if outcome_col is not None:
        df = df.assign(**{outcome_col: pd.to_numeric(df[outcome_col], errors='coerce')})

    n_before_null = len(df)
    df = df.dropna().reset_index(drop=True)
    n_null = n_before_null - len(df)

    print(f"🧹 clean_dataset: {n_start:,} rows in -> {len(df):,} rows out "
          f"({n_unknown:,} removed for 'UNKNOWN', {n_null:,} removed for a null in any column, incl. an unparsable outcome)")
    return df


def prepare_rule_df(full_df, rule, treatment_col='TempTreatment', encode=True):
    """
    The population of one rule, prepared exactly as algorithms/main.py does it: rows matching the
    rule's condition, condition column dropped, binary `treatment_col` (1 where the treatment
    attribute equals the prescribed value), treatment attribute dropped, boolean columns as 0/1, column names sanitized.
    Text (category) columns keep their values: they are NOT replaced by numbers (instructor, Dec 2026;
    see as_numeric). `encode` only controls the 0/1 conversion of boolean columns (kept for the callers).
    Returns None when the rule matches nothing or nobody is treated.
    """
    import re
    (c_attr, c_val), = rule["condition"].items()
    (t_attr, t_val), = rule["treatment"].items()
    if c_attr not in full_df.columns or t_attr not in full_df.columns:
        return None
    sub_df = full_df[full_df[c_attr] == c_val].drop(columns=[c_attr]).copy()
    if sub_df.empty:
        return None
    sub_df[treatment_col] = (sub_df[t_attr] == t_val).astype(int)
    sub_df = sub_df.drop(columns=[t_attr])
    if sub_df[treatment_col].sum() == 0:
        return None
    if encode:
        for column in sub_df.select_dtypes(include=['bool']).columns:
            sub_df[column] = sub_df[column].astype(int)
    return sub_df.rename(columns=lambda x: re.sub(r'[,:\[\]\{\}"]', '_', x))
