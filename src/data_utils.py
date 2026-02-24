"""
Data utilities for loading and processing 112 case data.

Handles parquet, CSV, and Excel formats from the Istanbul 112 EMS system.
All column names with embedded newlines are normalized on load.
"""

import json
from pathlib import Path
from typing import Optional

import pandas as pd

from .config import COLUMNS, PII_COLUMNS, TRIAGE_TR_TO_EN


def normalize_bp(bp_str: str) -> str:
    """
    Normalize blood pressure from Turkish EMS shorthand to standard mmHg.

    Turkish paramedics often record BP in shortened format:
      12/8 → 120/80,  16/10 → 160/100,  9/5 → 90/50

    The rule: if systolic < 30 and diastolic < 20, multiply both by 10.
    Values like 90/60 are already in standard format and left unchanged.
    """
    if not bp_str or bp_str in ("N/A", "-", "0/0", "nan", "None"):
        return bp_str
    try:
        parts = bp_str.strip().split("/")
        if len(parts) != 2:
            return bp_str
        systolic = int(parts[0])
        diastolic = int(parts[1])
        if systolic <= 0 or diastolic <= 0:
            return bp_str
        if systolic < 30 and diastolic < 20:
            return f"{systolic * 10}/{diastolic * 10}"
        return bp_str
    except (ValueError, TypeError):
        return bp_str


def _normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Normalize column names: strip leading/trailing whitespace and newlines,
    replace embedded newlines with spaces.
    """
    df.columns = [col.replace("\n", " ").replace("  ", " ").strip() for col in df.columns]
    return df


def load_case_data(filepath: str, anonymize: bool = True) -> pd.DataFrame:
    """
    Load 112 case data from parquet, CSV, or Excel.
    Normalizes column names and optionally strips PII.

    Args:
        filepath: path to parquet, CSV, or Excel file.
        anonymize: if True, drop PII columns (default True).

    Returns:
        DataFrame with normalized column names.
    """
    path = Path(filepath)
    if path.suffix == ".parquet":
        df = pd.read_parquet(filepath)
    elif path.suffix in (".xlsx", ".xls"):
        df = pd.read_excel(filepath)
    elif path.suffix == ".csv":
        df = pd.read_csv(filepath)
    else:
        raise ValueError(f"Unsupported file format: {path.suffix}")

    # Normalize column names (strip \n, extra whitespace)
    df = _normalize_columns(df)

    # Handle known alternate column names from older exports
    rename_map = {
        "ICD10 TANI ADI": COLUMNS["icd10_name"],
        "CINSIYET": COLUMNS["gender"],
        "CİNSİYET": COLUMNS["gender"],
        "SONUC": COLUMNS["result"],
        "SONUÇ": COLUMNS["result"],
        "TRIAJ": COLUMNS["triage"],
        "YAŞ": COLUMNS["age"],
    }
    for old_name, new_name in rename_map.items():
        if old_name in df.columns and new_name not in df.columns:
            df = df.rename(columns={old_name: new_name})

    # Replace "-" with NaN for vital signs (all stored as strings in parquet)
    vital_cols = [
        COLUMNS["blood_pressure"], COLUMNS["glucose"], COLUMNS["temperature"],
        COLUMNS["spo2"], COLUMNS["heart_rate"], COLUMNS["respiration_rate"],
    ]
    for col in vital_cols:
        if col in df.columns:
            df[col] = df[col].replace("-", pd.NA)
            df[col] = df[col].replace("0", pd.NA)

    # Strip PII columns if requested
    if anonymize:
        pii_to_drop = [c for c in PII_COLUMNS if c in df.columns]
        if pii_to_drop:
            df = df.drop(columns=pii_to_drop)

    return df


def prepare_test_set(
    df: pd.DataFrame,
    n_red: int = 50,
    n_yellow: int = 50,
    n_green: int = 80,
    n_black: int = 20,
    random_state: int = 42,
) -> pd.DataFrame:
    """
    Create a balanced test set from case data.

    Filters out rows with missing triage or missing ICD10 diagnosis,
    then samples proportionally by triage level.
    """
    triage_col = COLUMNS["triage"]
    icd10_col = COLUMNS["icd10_name"]

    # Filter rows that have valid triage and diagnosis
    valid = df[
        df[triage_col].notna()
        & (df[triage_col] != "-")
        & (df[triage_col] != "Sosyal Edikasyon")
    ].copy()

    if icd10_col in valid.columns:
        valid = valid[valid[icd10_col].notna() & (valid[icd10_col] != "-")]

    samples = []
    for triage_values, count in [
        (["Kırmızı Kod", "Kırmızı"], n_red),
        (["Sarı Kod", "Sarı"], n_yellow),
        (["Yeşil Kod", "Yeşil"], n_green),
        (["Siyah Kod", "Siyah"], n_black),
    ]:
        subset = valid[valid[triage_col].isin(triage_values)]
        n = min(count, len(subset))
        if n > 0:
            samples.append(subset.sample(n=n, random_state=random_state))

    if not samples:
        return pd.DataFrame()

    return pd.concat(samples, ignore_index=True)


def case_row_to_patient_data(row: pd.Series) -> dict:
    """
    Convert a 112 case report row to the patient_data dict format
    expected by the SmartDispatch pipeline.
    """
    gender_raw = str(row.get(COLUMNS["gender"], ""))
    gender = "Male" if gender_raw.upper() in ("E", "ERKEK") else "Female"

    # Age can be a string like "65" or "Kişisi Yok"
    age_raw = row.get(COLUMNS["age"], "Unknown")
    try:
        age = int(float(str(age_raw)))
    except (ValueError, TypeError):
        age = "Unknown"

    return {
        "age": age,
        "gender": gender,
        "complaint": _safe_str(row.get(COLUMNS["icd10_name"], "Not specified")),
        "blood_pressure": normalize_bp(_safe_str(row.get(COLUMNS["blood_pressure"], "N/A"))),
        "heart_rate": _safe_str(row.get(COLUMNS["heart_rate"], "N/A")),
        "spo2": _safe_str(row.get(COLUMNS["spo2"], "N/A")),
        "glucose": _safe_str(row.get(COLUMNS["glucose"], "N/A")),
        "temperature": _safe_str(row.get(COLUMNS["temperature"], "N/A")),
        "respiration_rate": _safe_str(row.get(COLUMNS["respiration_rate"], "N/A")),
        "consciousness": _safe_str(row.get(COLUMNS["consciousness"], "Alert")),
        "additional_info": f"District: {row.get(COLUMNS['district'], 'N/A')}",
        "district": _safe_str(row.get(COLUMNS["district"], "")),
        "lat": _safe_float(row.get(COLUMNS["case_lat"], 0)),
        "lon": _safe_float(row.get(COLUMNS["case_lon"], 0)),
        "call_hour": _extract_hour(row.get(COLUMNS["call_time"], "")),
    }


def get_actual_triage(row: pd.Series) -> str:
    """Get the actual triage level from a case row (in English)."""
    triage_tr = str(row.get(COLUMNS["triage"], "")).strip()
    return TRIAGE_TR_TO_EN.get(triage_tr, "UNKNOWN")


def load_hospital_reference(filepath: str) -> list[dict]:
    """Load hospital reference data from JSON."""
    with open(filepath, "r", encoding="utf-8") as f:
        return json.load(f)


def load_team_reference(filepath: str) -> list[dict]:
    """Load team/station reference data from JSON."""
    with open(filepath, "r", encoding="utf-8") as f:
        return json.load(f)


def _safe_float(value) -> float:
    """Safely convert a value to float."""
    try:
        return float(value)
    except (ValueError, TypeError):
        return 0.0


def _safe_str(value) -> str:
    """Convert to string, replacing NaN/None with 'N/A'."""
    if pd.isna(value):
        return "N/A"
    s = str(value).strip()
    return s if s and s != "-" else "N/A"


def _extract_hour(time_str) -> int:
    """Extract hour from a time string like '14:30:00'."""
    try:
        return int(str(time_str).split(":")[0])
    except (ValueError, IndexError):
        return 12
