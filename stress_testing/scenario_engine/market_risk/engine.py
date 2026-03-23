import pandas as pd
from typing import Dict, Any
from .mapping_config import MarketPortfolioConfig, MarketMappingConfig
from .loaders import _normalize_country_name

def run_market_stress(
    portfolio_df: pd.DataFrame,
    mapping_df: pd.DataFrame,
    portfolio_config: MarketPortfolioConfig,
    mapping_config: MarketMappingConfig,
    market_shocks: Dict[str, Any] 
) -> Dict[str, Any]:

    print("Running Market Risk Stress Engine...")

    p_id_col = portfolio_config.asset_id_col
    p_val_col = portfolio_config.market_value_col
    p_key_col = portfolio_config.user_risk_factor_col

    m_key_col = mapping_config.user_risk_factor_col
    m_sheet_col = mapping_config.ccar_sheet_col
    m_factor_col = mapping_config.ccar_factor_col
    m_maturity_col = mapping_config.ccar_maturity_col
    
    print(f"Joining portfolio and mapping on key: '{p_key_col}' <-> '{m_key_col}'")
    
    merged_df = portfolio_df.merge(
        mapping_df,
        left_on=p_key_col,
        right_on=m_key_col,
        how="left"
    )

    results = []
    
    unmapped_assets = merged_df[merged_df[m_sheet_col].isna()]
    if not unmapped_assets.empty:
        print(f"Warning: {len(unmapped_assets)} assets had no mapping.")
        if len(unmapped_assets) < 10:
             print(f"   Unmapped Risk Factors: {unmapped_assets[p_key_col].unique()}")

    stressed_df = merged_df.dropna(subset=[m_sheet_col, m_factor_col])

    for index, row in stressed_df.iterrows():
        asset_id = row.get(p_id_col)
        try:
            market_value = pd.to_numeric(row[p_val_col], errors='coerce')
            
            ccar_sheet = row.get(m_sheet_col)
            ccar_factor = row.get(m_factor_col)
            ccar_maturity = row.get(m_maturity_col)

            if pd.isna(market_value):
                print(f"Skipping row {index} ({asset_id}): Invalid Market Value.")
                continue

            loss = 0.0
            shock_applied = 0.0
            
            shock_table = market_shocks.get(ccar_sheet)

            if shock_table is None:
                continue

            found_val = None

            if ccar_factor in shock_table:
                found_val = shock_table[ccar_factor]

            if found_val is None:
                norm_factor = _normalize_country_name(ccar_factor).lower()
                for k, v in shock_table.items():
                    if _normalize_country_name(str(k)).lower() == norm_factor:
                        found_val = v
                        break

            if found_val is None and '/' in str(ccar_factor):
                parts = str(ccar_factor).split('/')
                if len(parts) == 2:
                    rev_key = f"{parts[1]}/{parts[0]}"
                    if rev_key in shock_table:
                        found_val = shock_table[rev_key]

            if found_val is not None:
                if isinstance(found_val, dict):
                    if ccar_maturity in found_val:
                        shock_applied = found_val[ccar_maturity]
                    else:
                        shock_applied = None
                else:
                    shock_applied = found_val
            else:
                shock_applied = None

            if shock_applied is not None:
                loss = market_value * float(shock_applied)
                
                results.append({
                    "Asset_ID": asset_id,
                    "Risk_Factor_ID": row.get(p_key_col),
                    "Market_Value": market_value,
                    "CCAR_Sheet": ccar_sheet,
                    "CCAR_Factor": ccar_factor,
                    "Shock_Applied": shock_applied,
                    "P_L_Loss": loss
                })
            
        except Exception as e:
            print(f"Error processing row {index} ({asset_id}): {e}")

    results_df = pd.DataFrame(results)
    
    if results_df.empty:
        print("No losses calculated. Check mappings vs shock file.")
        return {"total_loss": 0.0, "loss_by_risk_factor": {}, "detailed_results": pd.DataFrame()}

    total_loss = results_df["P_L_Loss"].sum()
    loss_by_factor = results_df.groupby("Risk_Factor_ID")["P_L_Loss"].sum()

    print(f"Market Risk Stress Test complete. Total Loss: {total_loss:,.2f}")
    
    return {
        "total_loss": total_loss,
        "loss_by_risk_factor": loss_by_factor.to_dict(),
        "detailed_results": results_df
    }