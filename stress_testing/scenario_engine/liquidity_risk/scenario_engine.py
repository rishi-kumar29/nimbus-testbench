import pandas as pd
from typing import Dict, Any, List
from .calculators import LCRCalculator, NSFRCalculator
from .mapping_config import LCRMappingConfig


class StressTestEngine:
    def __init__(self, lcr_calculator: LCRCalculator, 
                 nsfr_calculator: NSFRCalculator,
                 scenario_definitions_df: pd.DataFrame,
                 lcr_mapping_config: LCRMappingConfig):
        self.lcr_calculator = lcr_calculator
        self.nsfr_calculator = nsfr_calculator
        self.scenario_definitions_df = scenario_definitions_df
        self.lcr_mapping_config = lcr_mapping_config
        
        self.available_scenarios = self._extract_scenarios()
    
    def _extract_scenarios(self) -> List[str]:
        if 'Scenario ID' not in self.scenario_definitions_df.columns:
            raise ValueError("Scenario definitions file must have a 'Scenario ID' column.")
        return self.scenario_definitions_df['Scenario ID'].unique().tolist()
    
    def run_lcr_stress_test(self, raw_data_df: pd.DataFrame, 
                            lcr_mapping_df: pd.DataFrame) -> pd.DataFrame:
        results = []
        
        for scenario_id in self.available_scenarios:
            try:
                scenario_data = self.scenario_definitions_df[
                    self.scenario_definitions_df['Scenario ID'] == scenario_id
                ].iloc[0]
                
                lcr_result = self.lcr_calculator.calculate(
                    raw_data_df, 
                    lcr_mapping_df, 
                    scenario_data 
                )
                
               
                row_data = {
                    'Scenario': scenario_id,
                    'LCR_Ratio': lcr_result['lcr_ratio'],
                    'Total_HQLA': lcr_result['total_hqla'],
                    'Net_Outflows': lcr_result['net_outflows'],
                    'Total_Outflows': lcr_result['total_outflows'],
                    'Total_Inflows': lcr_result['total_inflows'],
                    'Capped_Inflows': lcr_result.get('capped_inflows', 0),
                    'HQLA_Level_1': lcr_result['hqla_breakdown'].get('Level 1 Assets', {}).get('adjusted_balance', 0),
                    'HQLA_Level_2A': lcr_result['hqla_breakdown'].get('Level 2A Assets', {}).get('adjusted_balance', 0),
                    'HQLA_Level_2B': lcr_result['hqla_breakdown'].get('Level 2B Assets', {}).get('adjusted_balance', 0),
                }
                
            
                outflow_details = lcr_result.get('outflow_breakdown', {})
                for k, v in outflow_details.items():
                    if k != 'total_outflows': row_data[f'OUT_{k}'] = v
                        
             
                inflow_details = lcr_result.get('inflow_breakdown', {})
                for k, v in inflow_details.items():
                    if k != 'total_inflows': row_data[f'IN_{k}'] = v

                results.append(row_data)
                
            except Exception as e:
                print(f"⚠️ Error calculating LCR for scenario '{scenario_id}': {str(e)}")
                results.append({'Scenario': scenario_id, 'LCR_Ratio': None, 'Error': str(e)})
        
        return pd.DataFrame(results).fillna(0)
    

    def run_nsfr_calculation(self, balance_df: pd.DataFrame, 
                            nsfr_mapping_df: pd.DataFrame) -> Dict[str, Any]:
        required_cols = [
            self.nsfr_calculator.config.bs_line_item_col,
            self.nsfr_calculator.config.nsfr_category_col,
            self.nsfr_calculator.config.nsfr_weight_col
        ]
        
        normalized_mapping_cols = {c.strip().replace("_", "").lower() for c in nsfr_mapping_df.columns}
        
        for required in required_cols:
            norm_required = required.strip().replace("_", "").lower()
            if norm_required not in normalized_mapping_cols:
                error_msg = (
                    f"NSFR mapping file is invalid. Missing required column for calculation: '{required}'. "
                    "Ensure your mapping file contains a column for 'BS Lineitems', 'NSFR Category (L1)', and the 'NSFR Weight'."
                )
                print(f"ERROR: {error_msg}")
                return {
                    'nsfr_ratio': None, 'total_asf': None, 'total_rsf': None, 
                    'asf_breakdown': {}, 'rsf_breakdown': {}, 'error': error_msg
                }

        try:
            nsfr_result = self.nsfr_calculator.calculate(balance_df, nsfr_mapping_df)
            return nsfr_result
        except Exception as e:
            print(f"Error during NSFR calculation: {str(e)}")
            return {
                'nsfr_ratio': None,
                'total_asf': None,
                'total_rsf': None,
                'asf_breakdown': {},
                'rsf_breakdown': {},
                'error': str(e)
            }
    
    def run_comprehensive_stress_test(self, 
                                      raw_data_df: pd.DataFrame,
                                      balance_df: pd.DataFrame,
                                      lcr_mapping_df: pd.DataFrame,
                                      nsfr_mapping_df: pd.DataFrame) -> Dict[str, Any]:
        lcr_results = self.run_lcr_stress_test(raw_data_df, lcr_mapping_df)
        
        nsfr_result = self.run_nsfr_calculation(balance_df, nsfr_mapping_df)
        
        baseline_lcr_row = lcr_results[lcr_results['Scenario'].str.contains('Base', case=False)]
        baseline_lcr = baseline_lcr_row['LCR_Ratio'].iloc[0] if not baseline_lcr_row.empty else None

        return {
            'lcr_results': lcr_results,
            'nsfr_result': nsfr_result,
            'available_scenarios': self.available_scenarios,
            'summary': {
                'lcr_baseline': baseline_lcr,
                'nsfr_ratio': nsfr_result.get('nsfr_ratio'),
                'total_scenarios': len(self.available_scenarios)
            }
        }
    
    def get_scenario_summary(self, results_df: pd.DataFrame) -> pd.DataFrame:
        summary = results_df.describe()
        if not results_df['LCR_Ratio'].isna().all() and not results_df.empty:
            summary.loc['min_lcr_scenario'] = results_df.loc[results_df['LCR_Ratio'].idxmin(), 'Scenario']
            summary.loc['max_lcr_scenario'] = results_df.loc[results_df['LCR_Ratio'].idxmax(), 'Scenario']
        else:
            summary.loc['min_lcr_scenario'] = None
            summary.loc['max_lcr_scenario'] = None
            
        return summary