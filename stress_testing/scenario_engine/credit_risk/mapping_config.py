from dataclasses import dataclass
from typing import List

@dataclass
class CreditPortfolioConfig:
    asset_id_col: str = "asset_id"
    segment_col: str = "segment"
    ead_col: str = "ead"
    pd_col: str = "pd"
    lgd_col: str = "lgd"

    def get_required_columns(self) -> List[str]:
        return [
            self.asset_id_col, 
            self.segment_col, 
            self.ead_col, 
            self.pd_col, 
            self.lgd_col
        ]

@dataclass
class CreditModelConfig:
    segment_col: str = "segment"
    param_col: str = "parameter_to_stress"  # e.g. "PD" or "LGD"
    driver_col: str = "macro_driver"        # e.g. "GDP", "Unemployment"
    coeff_col: str = "coefficient"
    intercept_col: str = "intercept"

    def get_required_columns(self) -> List[str]:
        return [
            self.segment_col, 
            self.param_col, 
            self.driver_col, 
            self.coeff_col, 
            self.intercept_col
        ]

