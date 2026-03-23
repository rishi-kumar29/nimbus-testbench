import pandas as pd
from typing import Dict, Any, Union
import warnings

warnings.simplefilter(action='ignore', category=FutureWarning)

def _normalize_country_name(country: str) -> str:
    if pd.isna(country): return ""
    country = str(country).strip()
    country_mappings = {
        "united states": ["u.s.", "u.s.a.", "usa", "united states of america", "us"],
        "japan": ["jpn"],
        "austria": ["aut"],
        "germany": ["deu", "ger"],
        "united kingdom": ["uk", "gbr", "britain", "great britain"],
    }
    country_lower = country.lower()
    for standard_name, variations in country_mappings.items():
        if country_lower == standard_name or country_lower in variations:
            return standard_name.title()
    return country

def _clean_percentage(val: Union[str, float]) -> float:
    if pd.isna(val): return pd.NA
    s_val = str(val).strip()
    if s_val == "" or s_val.lower() in ["nan", "none", "-"]: return pd.NA
    
    if s_val.startswith('(') and s_val.endswith(')'):
        s_val = '-' + s_val[1:-1]
        
    is_percent = '%' in s_val
    s_val = s_val.replace('%', '').replace(',', '').replace(' bps', '')
    
    try:
        num = float(s_val)
        if is_percent:
            return num / 100.0
        return num
    except ValueError:
        return pd.NA

def load_custom_csv(csv_file_path: str) -> Dict[str, Any]:
    print(f"Loading Custom CSV from {csv_file_path}")
    try:
        df = pd.read_csv(csv_file_path)
    except Exception as e:
        print(f"Error reading CSV: {e}")
        return {}
        
    df.columns = [str(c).lower().strip() for c in df.columns]
    shocks_data = {}
    
    group_col = next((c for c in df.columns if 'group' in c or 'sheet' in c), None)
    factor_col = next((c for c in df.columns if 'factor' in c or 'risk' in c), None)
    mat_col = next((c for c in df.columns if 'maturity' in c or 'tenor' in c), None)
    shock_col = next((c for c in df.columns if 'shock' in c or 'value' in c), None)
    
    if not all([group_col, factor_col, shock_col]):
        print("CSV missing required columns.")
        return {}

    for _, row in df.iterrows():
        group = str(row[group_col]).strip()
        factor = str(row[factor_col]).strip()
        shock = _clean_percentage(row[shock_col])
        
        if pd.isna(shock): continue
        if group not in shocks_data: shocks_data[group] = {}
            
        if mat_col and pd.notna(row[mat_col]):
            maturity = str(row[mat_col]).strip()
            if factor not in shocks_data[group] or not isinstance(shocks_data[group].get(factor), dict):
                shocks_data[group][factor] = {}
            shocks_data[group][factor][maturity] = shock
        else:
            shocks_data[group][factor] = shock
            
    return shocks_data


def load_ccar_excel(scenario_file_path: str) -> Dict[str, Any]:
    print(f"Loading CCAR Scenarios from {scenario_file_path}")
    shocks_data = {}
    
    try:
        df_raw = pd.read_excel(scenario_file_path, sheet_name="Equity by Geography", header=None)
        header_idx = None
        
        for idx, row in df_raw.head(10).iterrows():
            row_vals = [str(v).lower() for v in row.values[:5]]
            if "country" in row_vals:
                header_idx = idx
                break
        
        if header_idx is not None:
            df = pd.read_excel(scenario_file_path, sheet_name="Equity by Geography", header=header_idx)
            
            country_col = next((c for c in df.columns if "country" in str(c).lower()), None)
            shock_col = next((c for c in df.columns if "shock" in str(c).lower()), None)
            
            if country_col and shock_col:
                eq_shocks = {}
                for _, row in df.iterrows():
                    c = str(row[country_col]).strip()
                    if c.lower() in ['nan', '', 'country']: continue
                    
                    val = _clean_percentage(row[shock_col])
                    if pd.notna(val):
                        eq_shocks[c] = val
                
                shocks_data["Equity by Geography"] = eq_shocks
                print(f" Loaded Equity. Found {len(eq_shocks)} countries.")
    except Exception as e:
        print(f"Error loading Equity: {e}")

    try:
        df_raw = pd.read_excel(scenario_file_path, sheet_name="FX Spot", header=None)
        header_idx = None
        
        for idx, row in df_raw.head(10).iterrows():
            row_vals = [str(v).lower() for v in row.values[:5]]
            if "currency 1" in row_vals or "currency1" in row_vals:
                header_idx = idx
                break
                
        if header_idx is not None:
            df = pd.read_excel(scenario_file_path, sheet_name="FX Spot", header=header_idx)
            
            fx_shocks = {}
            
            c1_idx = 0
            c2_idx = 1
            shock_idx = -1
            for i, c in enumerate(df.columns):
                if "shock" in str(c).lower() or "change" in str(c).lower():
                    shock_idx = i
                    break
            
            if shock_idx != -1:
                for _, row in df.iterrows():
                    c1 = str(row.iloc[c1_idx]).strip()
                    c2 = str(row.iloc[c2_idx]).strip()
                    val = _clean_percentage(row.iloc[shock_idx])
                    
                    if len(c1) == 3 and len(c2) == 3 and pd.notna(val):
                        fx_shocks[f"{c1}/{c2}"] = val
                        
                shocks_data["FX Spot"] = fx_shocks
                print(f"  Loaded FX Spot. Found {len(fx_shocks)} pairs.")
    except Exception as e:
        print(f"Error loading FX Spot: {e}")

    try:
        df_raw = pd.read_excel(scenario_file_path, sheet_name="Rates DV01", header=None)
        header_idx = None
        
        for idx, row in df_raw.head(10).iterrows():
            row_str = str(row.values).lower()
            if "maturity" in row_str or "10y" in row_str:
                header_idx = idx
                break
        
        if header_idx is not None:
            df = pd.read_excel(scenario_file_path, sheet_name="Rates DV01", header=header_idx)
            
            curr_col = next((c for c in df.columns if "currency" in str(c).lower()), df.columns[0])
            instr_col = next((c for c in df.columns if "instrument" in str(c).lower()), None)
            mat_col = next((c for c in df.columns if "maturity" in str(c).lower()), None)
            shock_col = next((c for c in df.columns if "shock" in str(c).lower() or "bps" in str(c).lower()), None)
            
            if not mat_col: mat_col = df.columns[2]
            if not shock_col: shock_col = df.columns[3]

            rates_shocks = {}
            
            for _, row in df.iterrows():
                curr = str(row[curr_col]).strip()
                if curr.lower() in ['nan', 'currency', '']: continue
                
                instr = str(row[instr_col]).strip() if instr_col else "General"
                
                mat = str(row[mat_col]).strip()
                val = row[shock_col]
                
                if isinstance(val, str):
                    val = val.replace('(', '-').replace(')', '')
                val = pd.to_numeric(val, errors='coerce')
                
                if pd.notna(val):
                    key = f"{curr}-{instr}"
                    if key not in rates_shocks: rates_shocks[key] = {}
                    rates_shocks[key][mat] = val

            if len(rates_shocks) > 0:
                shocks_data["Rates DV01"] = rates_shocks
                print(f" Loaded Rates DV01. Found {len(rates_shocks)} curves.")
    except Exception as e:
        print(f"Error loading Rates: {e}")

    try:
        df_raw = pd.read_excel(scenario_file_path, sheet_name="Securitized Products", header=None)
        header_idx = None
        
        for idx, row in df_raw.head(10).iterrows():
            row_str = str(row.values).lower()
            if "vintage" in row_str:
                header_idx = idx
                break
                
        if header_idx is not None:
            df = pd.read_excel(scenario_file_path, sheet_name="Securitized Products", header=header_idx)
            
            cat_col = next((c for c in df.columns if "category" in str(c).lower()), df.columns[0])
            rat_col = next((c for c in df.columns if "rating" in str(c).lower()), df.columns[1])
            vin_col = next((c for c in df.columns if "vintage" in str(c).lower()), df.columns[2])
            shock_col = next((c for c in df.columns if "shock" in str(c).lower()), df.columns[3])
            
            sp_shocks = {}
            for _, row in df.iterrows():
                cat = str(row[cat_col]).strip()
                if cat.lower() in ['nan', 'category', '']: continue
                
                rat = str(row[rat_col]).strip()
                vin = str(row[vin_col]).strip()
                val = _clean_percentage(row[shock_col])
                
                if pd.notna(val):
                    key = f"{cat}-{rat}"
                    if key not in sp_shocks: sp_shocks[key] = {}
                    sp_shocks[key][vin] = val
                    
            shocks_data["Securitized Products"] = sp_shocks
            print(f" Loaded Securitized Products. Found {len(sp_shocks)} categories.")
            
    except Exception as e:
        print(f"Error loading Securitized Products: {e}")

    print("Loading Complete")
    return shocks_data


def load_generic_excel(file_path: str, sheet_name: str = 0, 
                       factor_col: str = "Risk_Factor", 
                       shock_col: str = "Shock",
                       maturity_col: str = None) -> Dict[str, Any]:
    print(f"Loading Generic Excel: {file_path} [{sheet_name}]")
    try:
        df = pd.read_excel(file_path, sheet_name=sheet_name)
        
        df.columns = [str(c).strip() for c in df.columns]
        
        if factor_col not in df.columns or shock_col not in df.columns:
            print(f"Error: Columns '{factor_col}' or '{shock_col}' not found in sheet.")
            print(f"   Available columns: {list(df.columns)}")
            return {}
            
        shocks = {}
        for _, row in df.iterrows():
            factor = str(row[factor_col]).strip()
            shock = _clean_percentage(row[shock_col])
            
            if pd.isna(shock): continue
            
            if maturity_col and maturity_col in df.columns:
                mat = str(row[maturity_col]).strip()
                if factor not in shocks: shocks[factor] = {}
                shocks[factor][mat] = shock
            else:
                shocks[factor] = shock
                
        print(f"Loaded {len(shocks)} factors.")
        return shocks
        
    except Exception as e:
        print(f"Error: {e}")
        return {}