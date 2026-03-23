import numpy as np
from ..transformer import Transformer

class DisparateImpactRemover(Transformer):
    """
    Geometric Repair (Feldman et al.) to align feature distributions.
    """
    def __init__(self, repair_level=1.0, sensitive_attribute=''):
        super().__init__(repair_level=repair_level)
        
        if not 0.0 <= repair_level <= 1.0:
            raise ValueError("'repair_level' must be between 0.0 and 1.0.")
        
        self.repair_level = repair_level
        self.sensitive_attribute = sensitive_attribute

    def fit_transform(self, dataset):
        target_attr = self.sensitive_attribute or dataset.protected_attribute_names[0]
        
        if target_attr in dataset.protected_attribute_names:
            p_idx = dataset.protected_attribute_names.index(target_attr)
            sensitive_values = dataset.protected_attributes[:, p_idx]
        
        elif target_attr in dataset.feature_names:
            f_idx = dataset.feature_names.index(target_attr)
            sensitive_values = dataset.features[:, f_idx]
        
        else:
            raise ValueError(f"Attribute '{target_attr}' not found in protected attributes or features.")

        repaired_dataset = dataset.copy()
        features = repaired_dataset.features.copy()
        
        num_cols = features.shape[1]
        
        for col_idx in range(num_cols):
            col_name = dataset.feature_names[col_idx]
            
            if col_name == target_attr:
                continue
                
            col_data = features[:, col_idx]
            
            repaired_col = self._repair_column(col_data, sensitive_values, self.repair_level)
            features[:, col_idx] = repaired_col

        repaired_dataset.features = features
        return repaired_dataset

    def _repair_column(self, col_data, sensitive_values, repair_level):
        """
        Internal implementation of Feldman's Geometric Repair.
        """
        groups = np.unique(sensitive_values)
        quantiles = np.linspace(0, 1, min(len(col_data), 1000))
        
        group_quantile_vals = {}
        for g in groups:
            mask = (sensitive_values == g)
            group_data = col_data[mask]
            if len(group_data) > 0:
                group_quantile_vals[g] = np.nanpercentile(group_data, quantiles * 100)
            else:
                group_quantile_vals[g] = np.zeros_like(quantiles)

        all_vals = np.array(list(group_quantile_vals.values()))
        median_distribution = np.median(all_vals, axis=0)
        
        repaired_data = np.zeros_like(col_data)
        
        for g in groups:
            mask = (sensitive_values == g)
            group_data = col_data[mask]
            
            if len(group_data) == 0: continue
            
            target_values = np.interp(group_data, group_quantile_vals[g], median_distribution)
            
            repaired_block = (1.0 - repair_level) * group_data + repair_level * target_values
            repaired_data[mask] = repaired_block
            
        return repaired_data