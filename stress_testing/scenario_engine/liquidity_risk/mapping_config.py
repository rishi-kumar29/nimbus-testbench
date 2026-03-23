from dataclasses import dataclass
from typing import List, Optional


@dataclass
class LCRMappingConfig:
    # LCR category columns
    lcr_category_col: str = "LCR_Lineitems_L1"  # Main LCR category (HQLA, Cash Outflows, etc.)
    lcr_subcategory_col: str = "LCR_Lineitems_L2"  # Subcategory (Level 1 Assets, Outflow Deposits, etc.)
    lcr_detail_col: str = "LCR_Lineitems_L3"  # Detailed description
    
    # Balance sheet mapping columns
    bs_line_item_col: str = "BS_Lineitems"  # Balance sheet line item name
    gl_code_desc_col: str = "GL_Code_Desc"  # GL code description
    balance_type_col: str = "Balance Type"  # Type of balance (GL Level, etc.)
    
    def get_required_columns(self) -> List[str]:
        return [
            self.lcr_category_col,
            self.lcr_subcategory_col,
            self.lcr_detail_col,
            self.bs_line_item_col,
            self.gl_code_desc_col,
            self.balance_type_col
        ]


@dataclass
class NSFRMappingConfig:
    nsfr_category_col: str = "NSFR_Lineitems_L1" 
    nsfr_subcategory_col: str = "NSFR_Lineitems_L4"
    nsfr_detail_col: str = "NSFR_Lineitems_L5"
    nsfr_subdetail_col: str = "NSFR_Lineitems_L3" 
    nsfr_final_col: str = "NSFR_Lineitems_L2"
    
    nsfr_weight_col: str = "NSFR_Weight" 
    
    bs_line_item_col: str = "BS_Lineitems"
    
    def get_required_columns(self) -> List[str]:
        """Return list of required columns for NSFR mapping files."""
        return [
            self.nsfr_category_col,
            self.nsfr_subcategory_col,
            self.nsfr_detail_col,
            self.nsfr_subdetail_col,
            self.nsfr_final_col,
            self.bs_line_item_col,
            self.nsfr_weight_col
        ]

@dataclass
class BalanceSheetConfig:
    line_item_col: str = "Line Items"
    balance_col: str = "Total"
    
    def get_required_columns(self) -> List[str]:
        return [self.line_item_col, self.balance_col]