"""
preprocessing.py
----------------
Data loading, filtering, label construction, and feature engineering
for the HCC-SPML framework.

Pipeline
--------
  1. Load raw clinical dataset (Excel or CSV)
  2. Sample selection  — surgery code > 20  AND  death cause ∈ {C22.0, 0000}
  3. Date conversion   — ROC calendar (YYYMMDD int) → pandas Timestamp
  4. Survival months   — surgery date → last contact / death date
  5. Dual-label construction
       Task 1 : binary mortality            (1=alive, 0=deceased)
       Task 2 : 2-year survival (deceased only)  (1=survived≥24m, 0=<24m)
  6. Feature selection & min-max normalisation
  7. Missing value removal

Dataset note
------------
The original clinical dataset is NOT included in this repository due to
patient privacy regulations. See README.md for the expected data schema.
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler


# ---------------------------------------------------------------------------
# Column mapping  (raw Chinese names → clean English names)
# Adjust this mapping to match your own dataset's column names.
# ---------------------------------------------------------------------------
COLUMN_MAPPING = {
    "(1.5)性別":                        "gender",
    "(2.1)診斷年齡":                     "age",
    "(8.1)癌症部位特定因子1AFP":         "AFP",
    "(2.13)腫瘤大小":                    "tumor_size",
    "(2.10.2)病理分級/分化":             "histological_grade",
    "(2.13.2)淋巴管或血管侵犯":          "vascular_invasion",
    "(8.2)癌症部位特定因子2Fibrosis":    "fibrosis_score",
}

# Raw column names for filtering / date computation
SURGERY_CODE_COL  = "(4.1.4)申報醫院原發部位手術方式"
DEATH_CAUSE_COL   = "(5.6)死亡原因"
SURGERY_DATE_COL  = "(4.1.1)首次手術日期"
LAST_CONTACT_COL  = "(5.3)最後聯絡或死亡日期"
SURVIVAL_STATUS_COL = "(5.4)生存狀態"   # 1=alive, 0=deceased

# Derived column names
SURVIVAL_MONTHS_COL = "survival_months"
TASK1_LABEL = "label_mortality"      # 1=alive, 0=deceased
TASK2_LABEL = "label_2yr_survival"   # 1=survived≥24m, 0=<24m  (deceased only)

FEATURE_COLS = list(COLUMN_MAPPING.values())
TWO_YEAR_THRESHOLD = 24  # months


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _roc_to_date(roc_int) -> pd.Timestamp:
    """Convert ROC calendar integer YYYMMDD to pandas Timestamp."""
    s = str(int(roc_int))
    year  = int(s[:-4]) + 1911
    month = int(s[-4:-2])
    day   = int(s[-2:])
    return pd.Timestamp(year=year, month=month, day=day)


def _safe_roc_to_date(val) -> pd.Timestamp:
    try:
        return _roc_to_date(val)
    except Exception:
        return pd.NaT


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def load_data(filepath: str) -> pd.DataFrame:
    """
    Load raw clinical dataset from an Excel or CSV file.

    Parameters
    ----------
    filepath : str
        Path to the input file (.xlsx / .xls / .csv).

    Returns
    -------
    pd.DataFrame
    """
    if filepath.endswith(".csv"):
        return pd.read_csv(filepath)
    return pd.read_excel(filepath)


def filter_samples(df: pd.DataFrame) -> pd.DataFrame:
    """
    Apply HCC-SPML sample selection criteria:
      - Surgery code > 20  (definitive liver resection)
      - Death cause ∈ {'C22.0', '0000'}
          C22.0 = liver cancer-specific death
          0000  = still alive

    Parameters
    ----------
    df : pd.DataFrame  raw dataset

    Returns
    -------
    pd.DataFrame  filtered subset
    """
    n_before = len(df)
    mask = (
        (df[SURGERY_CODE_COL] > 20) &
        (df[DEATH_CAUSE_COL].isin(["C22.0", "0000"]))
    )
    df_out = df[mask].copy()
    print(f"[filter] {n_before} → {len(df_out)} samples "
          f"(removed {n_before - len(df_out)} non-qualifying rows)")
    return df_out


def compute_survival_months(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute survival_months from surgery date to last contact / death date.
    Rows with invalid or missing dates are dropped.

    Parameters
    ----------
    df : pd.DataFrame

    Returns
    -------
    pd.DataFrame  with added 'survival_months' column
    """
    df = df.copy()
    df["_surgery_date"]  = df[SURGERY_DATE_COL].apply(_safe_roc_to_date)
    df["_last_contact"]  = df[LAST_CONTACT_COL].apply(_safe_roc_to_date)

    n_before = len(df)
    df = df.dropna(subset=["_surgery_date", "_last_contact"])
    if len(df) < n_before:
        print(f"[dates] Dropped {n_before - len(df)} rows with invalid dates.")

    df[SURVIVAL_MONTHS_COL] = (
        (df["_last_contact"] - df["_surgery_date"]).dt.days / 30.44
    ).round(2)

    df = df[df[SURVIVAL_MONTHS_COL] > 0]
    df = df.drop(columns=["_surgery_date", "_last_contact"])
    return df


def construct_labels(df: pd.DataFrame) -> pd.DataFrame:
    """
    Construct dual prediction labels:

    Task 1 — Binary mortality classification
        label_mortality = 1 if patient is alive, 0 if deceased
        (directly from the survival status field)

    Task 2 — Two-year survival classification (deceased patients only)
        label_2yr_survival = 1 if survival_months >= 24, else 0

    Parameters
    ----------
    df : pd.DataFrame  must contain SURVIVAL_STATUS_COL and SURVIVAL_MONTHS_COL

    Returns
    -------
    pd.DataFrame  with added label columns
    """
    df = df.copy()
    df[TASK1_LABEL] = df[SURVIVAL_STATUS_COL].astype(int)  # 1=alive, 0=dead

    # Task 2 label is only meaningful for deceased patients
    df[TASK2_LABEL] = np.nan
    deceased_mask = df[TASK1_LABEL] == 0
    df.loc[deceased_mask, TASK2_LABEL] = (
        df.loc[deceased_mask, SURVIVAL_MONTHS_COL] >= TWO_YEAR_THRESHOLD
    ).astype(int)

    alive  = df[TASK1_LABEL].sum()
    dead   = (df[TASK1_LABEL] == 0).sum()
    over2y = int(df.loc[deceased_mask, TASK2_LABEL].sum())
    under2y = int((df.loc[deceased_mask, TASK2_LABEL] == 0).sum())

    print(f"[labels] Task 1 — alive: {alive}, deceased: {dead}  (total: {len(df)})")
    print(f"[labels] Task 2 — survived ≥2yr: {over2y}, <2yr: {under2y}  "
          f"(among {dead} deceased)")
    return df


def preprocess_task1(df: pd.DataFrame, scale: bool = True):
    """
    Full preprocessing pipeline for Task 1 (binary mortality classification).

    Steps
    -----
    1. Rename features to English
    2. Select feature columns + Task 1 label
    3. Drop rows with missing values
    4. Min-max normalise continuous features

    Parameters
    ----------
    df : pd.DataFrame  output of construct_labels()
    scale : bool  apply MinMaxScaler

    Returns
    -------
    X       : np.ndarray  (n_samples, n_features)
    y       : np.ndarray  (n_samples,)   binary {0, 1}
    scaler  : MinMaxScaler or None
    feature_names : list[str]
    """
    df = df.rename(columns=COLUMN_MAPPING)
    missing = [c for c in FEATURE_COLS if c not in df.columns]
    if missing:
        raise ValueError(
            f"Missing feature columns: {missing}\n"
            "Update COLUMN_MAPPING in preprocessing.py to match your dataset."
        )

    subset = df[FEATURE_COLS + [TASK1_LABEL]].dropna()
    print(f"[task1] Dataset: {len(subset)} samples, {len(FEATURE_COLS)} features.")
    print(f"[task1] Class balance — alive: {subset[TASK1_LABEL].sum()}, "
          f"deceased: {(subset[TASK1_LABEL]==0).sum()}")

    X = subset[FEATURE_COLS].values.astype(float)
    y = subset[TASK1_LABEL].values.astype(int)

    scaler = None
    if scale:
        scaler = MinMaxScaler()
        X = scaler.fit_transform(X)
        print("[task1] Min-max normalisation applied.")

    return X, y, scaler, FEATURE_COLS


def preprocess_task2(df: pd.DataFrame, scale: bool = True):
    """
    Full preprocessing pipeline for Task 2 (2-year survival, deceased only).

    Parameters
    ----------
    df : pd.DataFrame  output of construct_labels()
    scale : bool  apply MinMaxScaler

    Returns
    -------
    X       : np.ndarray
    y       : np.ndarray  binary {0, 1}
    scaler  : MinMaxScaler or None
    feature_names : list[str]
    """
    df = df.rename(columns=COLUMN_MAPPING)
    missing = [c for c in FEATURE_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing feature columns: {missing}")

    # Task 2 is restricted to deceased patients
    deceased = df[df[TASK1_LABEL] == 0].copy()
    subset = deceased[FEATURE_COLS + [TASK2_LABEL]].dropna()
    print(f"[task2] Dataset: {len(subset)} deceased patients.")
    print(f"[task2] Class balance — ≥2yr: {subset[TASK2_LABEL].sum()}, "
          f"<2yr: {(subset[TASK2_LABEL]==0).sum()}")

    X = subset[FEATURE_COLS].values.astype(float)
    y = subset[TASK2_LABEL].values.astype(int)

    scaler = None
    if scale:
        scaler = MinMaxScaler()
        X = scaler.fit_transform(X)
        print("[task2] Min-max normalisation applied.")

    return X, y, scaler, FEATURE_COLS


def full_pipeline(filepath: str, scale: bool = True):
    """
    End-to-end data preparation: load → filter → dates → labels → preprocess.

    Parameters
    ----------
    filepath : str
    scale : bool

    Returns
    -------
    dict with keys:
        'X1', 'y1', 'scaler1', 'feature_names'  — Task 1 data
        'X2', 'y2', 'scaler2'                    — Task 2 data
        'df'                                     — full processed dataframe
    """
    df = load_data(filepath)
    df = filter_samples(df)
    df = compute_survival_months(df)
    df = construct_labels(df)

    X1, y1, scaler1, feat_names = preprocess_task1(df, scale=scale)
    X2, y2, scaler2, _          = preprocess_task2(df, scale=scale)

    return {
        "X1": X1, "y1": y1, "scaler1": scaler1,
        "X2": X2, "y2": y2, "scaler2": scaler2,
        "feature_names": feat_names,
        "df": df,
    }
