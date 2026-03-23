from dataclasses import dataclass
from typing import List

@dataclass
class MarketPortfolioConfig:
    asset_id_col: str = "Asset_ID"
    market_value_col: str = "Market_Value"
    user_risk_factor_col: str = "Risk_Factor_ID"

    def get_required_columns(self) -> List[str]:
        return [self.asset_id_col, self.market_value_col, self.user_risk_factor_col]

@dataclass
class MarketMappingConfig:
    user_risk_factor_col: str = "Risk_Factor_ID"
    ccar_sheet_col: str = "CCAR_Sheet_Name"
    ccar_factor_col: str = "CCAR_Factor_Name"
    ccar_maturity_col: str = "CCAR_Maturity"

    def get_required_columns(self) -> List[str]:
        return [self.user_risk_factor_col, self.ccar_sheet_col, self.ccar_factor_col]