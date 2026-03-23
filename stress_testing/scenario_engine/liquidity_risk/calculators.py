import pandas as pd
import numpy as np
import re
from typing import Dict, Any, Optional
from typing import Dict, List
from pandas.api.types import is_numeric_dtype
from .mapping_config import LCRMappingConfig, NSFRMappingConfig

def normalize(text: str) -> str:
    if pd.isna(text):
        return ""
    s = str(text).lower()
    s = re.sub(r'[^a-z0-9]', '', s)
    return s


def auto_detect_cols(df: pd.DataFrame, candidates: list):
    for c in candidates:
        if c in df.columns:
            return c
    raise ValueError(f"Column not found. Tried: {candidates}")


class LCRCalculator:

    BASEL_HAIRCUTS = {
        'Level 1 Assets': 0.0,
        'Level 2A Assets': 0.15,
        'Level 2B Assets': 0.50,
    }

    def __init__(self, lcr_mapping_config: LCRMappingConfig, 
                 custom_haircuts: Optional[Dict[str, float]] = None):
        self.config = lcr_mapping_config
        
        self.haircuts = self.BASEL_HAIRCUTS.copy()
        
        if custom_haircuts:
            self.haircuts.update(custom_haircuts)
            print("Note: LCR Haircuts have been partially overridden by custom haircut configuration.")

    def _prepare_data(self, raw_data_df: pd.DataFrame, lcr_mapping_df: pd.DataFrame) -> pd.DataFrame:
        raw_data = raw_data_df.copy()
        lcr_map = lcr_mapping_df.copy()

        gl_code_col = auto_detect_cols(raw_data, [
            "GL_CODE", "GL Code", "GL_Code", "GL Number", "Account_No", "Account No", "Account_No"
        ])
        gl_desc_col = auto_detect_cols(raw_data, [
            "GL_Desc", "GL Description", "GL Description", "Description", "Account_Name", "Narration", "GLDesc"
        ])
        bs_item_col = auto_detect_cols(raw_data, [
            "BS_Lineitems", "BS Lineitems", "BS Line Item", "Line Items", "Line Item", "Item_Name", "Item Name"
        ])
        balance_col = auto_detect_cols(raw_data, [
            "Total", "Balance Amount", "Balance", "Amount", "Closing_Balance", "Closing Balance"
        ])

        raw_data = raw_data.rename(columns={balance_col: "Total"})

        raw_data["Total"] = pd.to_numeric(raw_data["Total"], errors="coerce").fillna(0)


        try:
            map_gl_desc_col = auto_detect_cols(lcr_map, [
                "GL_Code_Desc", "GL Code Desc", "GLCode_Desc", "GL Description", "GL_Desc",
                "GLDesc", "Description", "desc", "GL Code Description"
            ])
        except ValueError:
            raise ValueError("LCR mapping file missing a GL description column. Expected one of common variants.")

        if map_gl_desc_col != "GL_Code_Desc":
            lcr_map = lcr_map.rename(columns={map_gl_desc_col: "GL_Code_Desc"})

        try:
            map_bs_col = auto_detect_cols(lcr_map, [
                self.config.bs_line_item_col, "BS_Lineitems", "BS Lineitems", "BS Line Item",
                "BS_Line_Item", "BS Line", "BSLine", "BS_Item", "BS Item", "BSLineitems"
            ])
            if map_bs_col != self.config.bs_line_item_col:
                lcr_map = lcr_map.rename(columns={map_bs_col: self.config.bs_line_item_col})
        except ValueError:
            pass


        raw_data["gl_code_norm"] = raw_data[gl_code_col].apply(normalize)
        raw_data["gl_desc_norm"] = raw_data[gl_desc_col].apply(normalize)
        raw_data["bs_norm"] = raw_data[bs_item_col].apply(normalize)

        lcr_map["map_desc_norm"] = lcr_map["GL_Code_Desc"].apply(normalize)
        if self.config.bs_line_item_col in lcr_map.columns:
            lcr_map["map_bs_norm"] = lcr_map[self.config.bs_line_item_col].apply(normalize)
        else:
            lcr_map["map_bs_norm"] = ""

        raw_data["combo_norm"] = raw_data["bs_norm"] + raw_data["gl_desc_norm"]
        lcr_map["combo_norm"] = lcr_map["map_bs_norm"] + lcr_map["map_desc_norm"]

        merged = None

        possible_map_code_cols = [c for c in lcr_map.columns if normalize(c).find("gl") >= 0 and "desc" not in normalize(c)]
        if possible_map_code_cols:
            map_code_col = possible_map_code_cols[0]
            lcr_map["map_code_norm"] = lcr_map[map_code_col].apply(normalize) if map_code_col in lcr_map.columns else ""
            try:
                merged_try = raw_data.merge(lcr_map, left_on="gl_code_norm", right_on="map_code_norm", how="left")
                if merged_try[self.config.lcr_category_col].notna().sum() > 0:
                    merged = merged_try
                    print(f"Mapping successful using GL code column '{map_code_col}'")
            except Exception:
                merged = None

        if merged is None:
            merged_try = raw_data.merge(lcr_map, left_on="gl_desc_norm", right_on="map_desc_norm", how="left")
            mapped_count = merged_try[self.config.lcr_category_col].notna().sum() if self.config.lcr_category_col in merged_try.columns else 0
            if mapped_count > 0:
                merged = merged_try
                print(f"Mapping successful using GL description match (raw->mapping). Mapped: {mapped_count}")

        if merged is None:
            merged_try = raw_data.merge(lcr_map, left_on="combo_norm", right_on="combo_norm", how="left")
            mapped_count = merged_try[self.config.lcr_category_col].notna().sum() if self.config.lcr_category_col in merged_try.columns else 0
            if mapped_count > 0:
                merged = merged_try
                print(f"Mapping successful using BS+GL description combination. Mapped: {mapped_count}")

        if merged is None:
            merged_try = raw_data.merge(lcr_map, left_on=bs_item_col, right_on=self.config.bs_line_item_col, how="left")
            mapped_count = merged_try[self.config.lcr_category_col].notna().sum() if self.config.lcr_category_col in merged_try.columns else 0
            if mapped_count > 0:
                merged = merged_try
                print(f"Mapping successful by BS line-item direct match. Mapped: {mapped_count}")

        if merged is None:
            raise ValueError(
                "Unable to auto-map raw GL data to LCR mapping. "
                "Tried GL code match, description match, combo match and BS direct match. "
                "Please verify mapping file contains a description column (e.g. GL_Code_Desc / Description)."
            )

        unmapped = merged[merged[self.config.lcr_category_col].isna()] if self.config.lcr_category_col in merged.columns else merged
        if not unmapped.empty:
            print(f"WARNING: {len(unmapped)} GL accounts were not found in the LCR mapping.")
        print(f"LCR data preparation complete. {len(merged) - len(unmapped)} GL accounts successfully mapped.")

        if not is_numeric_dtype(merged['Total']):
            merged['Total'] = pd.to_numeric(merged['Total'], errors='coerce').fillna(0)
        merged['Total'] = merged['Total'].fillna(0)

        return merged


    def calculate(self, raw_data_df: pd.DataFrame, lcr_mapping_df: pd.DataFrame, scenario_data: pd.Series) -> Dict[str, Any]:
        scenario_name = scenario_data.get('Scenario ID', 'Current Scenario')

        lcr_data = self._prepare_data(raw_data_df, lcr_mapping_df)

        hqla_breakdown = self._calculate_hqla_basel3(lcr_data, scenario_data)
        
        outflow_breakdown = self._calculate_outflows_basel3(lcr_data, scenario_data)
        
        inflow_breakdown = self._calculate_inflows_basel3(lcr_data, scenario_data)
        
        total_outflows = outflow_breakdown.get('total_outflows', 0)
        total_inflows = inflow_breakdown.get('total_inflows', 0)
        
        capped_inflows = min(total_inflows, 0.75 * total_outflows) if total_outflows > 0 else 0
        net_outflows = max(0, total_outflows - capped_inflows)
        
        total_hqla = hqla_breakdown.get('total_hqla', 0)
        lcr_ratio = total_hqla / net_outflows if net_outflows > 0 else float('inf')
        
        print(f"LCR Calculation Debug for scenario '{scenario_name}':")
        print(f"   Total HQLA: {total_hqla:,.0f}")
        print(f"   Total Outflows: {total_outflows:,.0f}")
        print(f"   Total Inflows: {total_inflows:,.0f}")
        print(f"   Capped Inflows (75% of outflows): {capped_inflows:,.0f}")
        print(f"   Net Outflows: {net_outflows:,.0f}")
        print(f"   LCR Ratio: {lcr_ratio:.4f}")
        
        return {
            'lcr_ratio': lcr_ratio,
            'total_hqla': total_hqla,
            'net_outflows': net_outflows,
            'total_outflows': total_outflows,
            'total_inflows': total_inflows,
            'capped_inflows': capped_inflows,
            'hqla_breakdown': hqla_breakdown,
            'outflow_breakdown': outflow_breakdown,
            'inflow_breakdown': inflow_breakdown,
            'scenario': scenario_name
        }

    def _calculate_hqla_basel3(self, lcr_data: pd.DataFrame, scenario_data: pd.Series) -> Dict[str, Any]:
        hqla_data = lcr_data[lcr_data[self.config.lcr_category_col] == 'HQLA'].copy()
        
        if hqla_data.empty:
            print(f"WARNING: No HQLA data found after mapping.")
            return {'total_hqla': 0, 'Level 1 Assets': {'adjusted_balance': 0}, 'Level 2A Assets': {'adjusted_balance': 0}, 'Level 2B Assets': {'adjusted_balance': 0}}
        
        hqla_agg = hqla_data.groupby(self.config.lcr_subcategory_col)['Total'].sum()
        
        breakdown = {}
        level1_total, level2a_total, level2b_total = 0, 0, 0

        for subcategory, gross_balance in hqla_agg.items():
            haircut = self.haircuts.get(subcategory, 0.0)
            adjusted_balance = gross_balance * (1 - haircut)
            
            breakdown[subcategory] = {'gross_balance': gross_balance, 'haircut_rate': haircut, 'adjusted_balance': adjusted_balance}
            
            if subcategory == 'Level 1 Assets': level1_total += adjusted_balance
            elif subcategory == 'Level 2A Assets': level2a_total += adjusted_balance
            elif subcategory == 'Level 2B Assets': level2b_total += adjusted_balance
        
        # Basel III cap logic
        total_hqla_before_caps = level1_total + level2a_total + level2b_total
        level2_total = level2a_total + level2b_total
        level2_cap = (2/3) * level1_total 
        if level2_total > level2_cap and level2_total > 0:
             level2a_total *= (level2_cap / level2_total)
             level2b_total *= (level2_cap / level2_total)
        total_l1_l2a = level1_total + level2a_total
        level2b_cap = (15/85) * total_l1_l2a if total_l1_l2a > 0 else 0
        if level2b_total > level2b_cap and level2b_cap > 0:
            level2b_total = level2b_cap
        
        hqla_shock_rate = 1.0 - (scenario_data.get('decrease_hqla', 0) / 100.0)
        level1_total *= hqla_shock_rate
        level2a_total *= hqla_shock_rate
        level2b_total *= hqla_shock_rate
        
        breakdown.setdefault('Level 1 Assets', {'gross_balance': 0, 'haircut_rate': 0.0})['adjusted_balance'] = level1_total
        breakdown.setdefault('Level 2A Assets', {'gross_balance': 0, 'haircut_rate': 0.15})['adjusted_balance'] = level2a_total
        breakdown.setdefault('Level 2B Assets', {'gross_balance': 0, 'haircut_rate': 0.50})['adjusted_balance'] = level2b_total
        
        total_hqla = level1_total + level2a_total + level2b_total
        breakdown['total_hqla'] = total_hqla
        return breakdown

    def _calculate_outflows_basel3(self, lcr_data: pd.DataFrame, scenario_data: pd.Series) -> Dict[str, Any]:
        outflow_data = lcr_data[lcr_data[self.config.lcr_category_col] == 'Cash Outflows'].copy()
        
        if outflow_data.empty:
            print(f"WARNING: No Cash Outflows data found after mapping.")
            return {'total_outflows': 0}
            
        outflow_data['scenario_rate'] = outflow_data[self.config.lcr_detail_col].map(scenario_data)
        outflow_data['scenario_rate'] = pd.to_numeric(outflow_data['scenario_rate'], errors='coerce').fillna(100.0) / 100.0
        
        outflow_data['weighted_outflow'] = outflow_data['Total'] * outflow_data['scenario_rate']
        
        outflow_agg = outflow_data.groupby(self.config.lcr_subcategory_col)['weighted_outflow'].sum()
        
        breakdown = outflow_agg.to_dict()
        total_outflows = outflow_agg.sum()
        breakdown['total_outflows'] = total_outflows
        return breakdown

    def _calculate_inflows_basel3(self, lcr_data: pd.DataFrame, scenario_data: pd.Series) -> Dict[str, Any]:
        inflow_data = lcr_data[lcr_data[self.config.lcr_category_col] == 'Cash Inflows'].copy()

        if inflow_data.empty:
            print(f"WARNING: No Cash Inflows data found after mapping.")
            return {'total_inflows': 0}

        inflow_data['scenario_rate'] = inflow_data[self.config.lcr_detail_col].map(scenario_data)
        inflow_data['scenario_rate'] = pd.to_numeric(inflow_data['scenario_rate'], errors='coerce').fillna(100.0) / 100.0
        
        inflow_data['weighted_inflow'] = inflow_data['Total'] * inflow_data['scenario_rate']
        
        inflow_shock_rate = 1.0 - (scenario_data.get('decrease_inflows', 0) / 100.0)
        inflow_data['weighted_inflow'] *= inflow_shock_rate
        
        inflow_agg = inflow_data.groupby(self.config.lcr_subcategory_col)['weighted_inflow'].sum()

        breakdown = inflow_agg.to_dict()
        total_inflows = inflow_agg.sum()
        breakdown['total_inflows'] = total_inflows
        return breakdown


class NSFRCalculator:
    def __init__(self, nsfr_mapping_config: NSFRMappingConfig):
        self.config = nsfr_mapping_config


    def _normalize_cols(self, df):
        df = df.copy()
        df.columns = [c.strip().replace("_", "").replace("  ", " ") for c in df.columns]
        return df

    def _auto_detect_columns(self, df: pd.DataFrame, semantic_map: Dict[str, List[str]]):
        detected = {}
        normalized_cols = {
            col: col.lower().replace(" ", "").replace("_", "")
            for col in df.columns
        }
        for target_col, keywords in semantic_map.items():
            for col, norm in normalized_cols.items():
                if any(k in norm for k in keywords):
                    detected[target_col] = col
                    break
        return detected


    def calculate(self, balance_df: pd.DataFrame, nsfr_mapping_df: pd.DataFrame) -> Dict[str, Any]:

        balance_df = self._normalize_cols(balance_df)
        nsfr_mapping_df = self._normalize_cols(nsfr_mapping_df)
        
        semantic_map = {
            self.config.nsfr_category_col: ["nsfrlevel1", "category", "funding", "lineitemsl1"],
            self.config.nsfr_weight_col: ["weight", "factor", "ratio"],
            self.config.bs_line_item_col: ["bslineitems", "lineitems", "itemname", "description"],
        }
        
        try:
            total_col = auto_detect_cols(balance_df, ["Total", "Balance", "Amount", "Closing Balance"])
            balance_df = balance_df.rename(columns={total_col: "Total"})
            balance_df["Total"] = pd.to_numeric(balance_df["Total"], errors="coerce").fillna(0)
        except ValueError as e:
            raise ValueError(f"Balance sheet is missing a numeric balance column. Error: {e}")


        detected_map_cols = self._auto_detect_columns(nsfr_mapping_df, semantic_map)
        
        for target_col, found_col in detected_map_cols.items():
             nsfr_mapping_df.rename(columns={found_col: target_col}, inplace=True)
            
        try:
             bs_col_bal = auto_detect_cols(balance_df, [self.config.bs_line_item_col, "BSLineitems", "Item Name"])
             balance_df = balance_df.rename(columns={bs_col_bal: self.config.bs_line_item_col})
        except ValueError:
             raise ValueError("Balance sheet data is missing a line item column for mapping.")
             
        if self.config.bs_line_item_col not in nsfr_mapping_df.columns:
             try:
                 bs_col_map = auto_detect_cols(nsfr_mapping_df, ["BSLineitems", "Item Name", "BS Lineitems", "description"])
                 nsfr_mapping_df = nsfr_mapping_df.rename(columns={bs_col_map: self.config.bs_line_item_col})
             except ValueError:
                 raise ValueError("Could not find a matching Balance Sheet line item column in the NSFR mapping file for merging.")

        if self.config.nsfr_weight_col not in nsfr_mapping_df.columns:
             raise ValueError(f"NSFR mapping file is missing the required weight column: '{self.config.nsfr_weight_col}'.")
             

        merged_df = pd.merge(
            balance_df,
            nsfr_mapping_df,
            on=self.config.bs_line_item_col,
            how='left',
            suffixes=('_bal', '_map')
        )
 
        asf_data = merged_df[merged_df[self.config.nsfr_category_col] == 'Available stable funding'].copy()

        if not asf_data.empty:
            asf_data['asf_weight'] = pd.to_numeric(asf_data[self.config.nsfr_weight_col], errors='coerce').fillna(0.0)
            asf_data['adjusted_asf'] = asf_data['Total'] * asf_data['asf_weight']
        else:
            asf_data = pd.DataFrame(columns=['asf_weight', 'adjusted_asf', 'Total'])

        asf_breakdown = {}
        grouped_asf = asf_data.groupby(self.config.bs_line_item_col).agg(
            gross_balance=('Total', 'sum'),
            adjusted_asf=('adjusted_asf', 'sum'),
            asf_weight=('asf_weight', 'mean')
        )

        for category, row in grouped_asf.iterrows():
            if row['adjusted_asf'] > 0:
                asf_breakdown[category] = row.to_dict()

        total_asf = grouped_asf['adjusted_asf'].sum()

        rsf_data = merged_df[merged_df[self.config.nsfr_category_col] == 'Required stable funding'].copy()

        if not rsf_data.empty:
            rsf_data['rsf_weight'] = pd.to_numeric(rsf_data[self.config.nsfr_weight_col], errors='coerce').fillna(0.0)
            rsf_data['adjusted_rsf'] = rsf_data['Total'] * rsf_data['rsf_weight']
        else:
            rsf_data = pd.DataFrame(columns=['rsf_weight', 'adjusted_rsf', 'Total'])

        rsf_breakdown = {}
        grouped_rsf = rsf_data.groupby(self.config.bs_line_item_col).agg(
            gross_balance=('Total', 'sum'),
            adjusted_rsf=('adjusted_rsf', 'sum'),
            rsf_weight=('rsf_weight', 'mean')
        )

        for category, row in grouped_rsf.iterrows():
            if row['adjusted_rsf'] > 0:
                rsf_breakdown[category] = row.to_dict()

        total_rsf = grouped_rsf['adjusted_rsf'].sum()

        nsfr_ratio = total_asf / total_rsf if total_rsf > 0 else 0.0

        print("NSFR Calculation:")
        print(f"   Total ASF: {total_asf:,.0f}")
        print(f"   Total RSF: {total_rsf:,.0f}")
        print(f"   NSFR Ratio: {nsfr_ratio:.4f}")

        return {
            "nsfr_ratio": nsfr_ratio,
            "total_asf": total_asf,
            "total_rsf": total_rsf,
            "asf_breakdown": asf_breakdown,
            "rsf_breakdown": rsf_breakdown
        }