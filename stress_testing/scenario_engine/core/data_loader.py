import os
import pandas as pd
from typing import List, Optional, Dict, Any, Tuple
import re

SUPPORTED_EXT = [".csv", ".xlsx", ".xls"]

def _read_file(path: str) -> pd.DataFrame:
    ext = os.path.splitext(path)[1].lower()
    if ext == ".csv":
        return pd.read_csv(path, dtype=str)
    elif ext in (".xlsx", ".xls"):
        return pd.read_excel(path, dtype=str)
    else:
        raise ValueError(f"Unsupported file type: {ext}")

def load_data(path: str, numeric_columns: Optional[List[str]] = None, 
              drop_na: bool = False, normalize_numbers: bool = True) -> pd.DataFrame:
    df = _read_file(path)
    df.columns = [c.strip() for c in df.columns]

    if normalize_numbers:
        def norm_cell(v):
            if pd.isna(v): return v
            if isinstance(v, str):
                s = v.strip()
                if re.match(r'^\(.*\)$', s):
                    s = "-" + s[1:-1]
                s = s.replace(",", "").replace(" ", "")
                if re.match(r'^-?\d+(\.\d+)?$', s):
                    return s
                return v
            return v
        df = df.applymap(norm_cell)
    if numeric_columns is None:
        numeric_columns = []
        for col in df.columns:
            sample = df[col].dropna().head(20).astype(str)
            numeric_like = sample.apply(lambda s: bool(re.match(r'^-?\d+(\.\d+)?$', s.strip())))
            if numeric_like.sum() / max(1, len(sample)) > 0.6:
                numeric_columns.append(col)
    for col in numeric_columns:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col].astype(str).str.replace(r'[^\d\.-]', '', regex=True), errors='coerce')
    if drop_na:
        df = df.dropna(how='all')
    return df

def find_files_in_folder(folder: str) -> List[str]:
    files = []
    for f in os.listdir(folder):
        if os.path.splitext(f)[1].lower() in SUPPORTED_EXT:
            files.append(os.path.join(folder, f))
    return files

def auto_identify_files(folder: str) -> Dict[str, str]:
    candidates = find_files_in_folder(folder)
    roles = {}
    for p in candidates:
        try:
            df = load_data(p, numeric_columns=None, normalize_numbers=True)
        except Exception:
            continue
        cols = [c.lower() for c in df.columns]
        if any("scenario" in c for c in cols):
            roles.setdefault("scenarios", p)
        if any(k in cols for k in ["lcr_lineitems_l1", "lcr_lineitems_l2", "gl_code_desc"]):
            roles.setdefault("mapping_lcr", p)
        if any(k in cols for k in ["nsfr_level_1", "nsfr_level_4", "nsfr_level_5"]):
            roles.setdefault("mapping_nsfr", p)
        numeric_cols = df.select_dtypes(include="number").columns.tolist()
        if (len(df) < 100 and len(numeric_cols) >= 1) or ("total" in cols and "line" in " ".join(cols)):
            roles.setdefault("balance_summary", p)
        if len(df) >= 20 and any(k in cols for k in ["gl_code", "gl_code", "gl_code", "gl_desc", "balance amount", "balance"]):
            roles.setdefault("raw_gl", p)
    return roles

def validate_dataframe(df: pd.DataFrame, required_columns: List[str]) -> bool:
    missing_cols = [col for col in required_columns if col not in df.columns]
    
    if missing_cols:
        raise ValueError(f"The following required columns are missing from the data: {missing_cols}")
    
    return True