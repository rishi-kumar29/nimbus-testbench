def calculate_stressed_parameter(macro_value: float, 
                                 coefficient: float, 
                                 intercept: float) -> float:
    """
    Calculates the shock factor based on macro variable and coefficient.
    
    Formula: Shock = Intercept + (Coefficient * Macro_Value)
    
    Returns:
        float: The shock factor (e.g., 0.20 for a 20% increase, -0.05 for 5% decrease).
    """
    shock_factor = intercept + (coefficient * macro_value)
    return shock_factor

def calculate_expected_loss(pd: float, lgd: float, ead: float) -> float:
    """
    Calculates the Expected Loss (EL).
    Formula: EL = PD * LGD * EAD
    """
    if pd < 0 or lgd < 0 or ead < 0:
        return 0.0
        
    return pd * lgd * ead