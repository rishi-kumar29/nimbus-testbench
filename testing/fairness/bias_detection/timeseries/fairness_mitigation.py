import pandas as pd
import numpy as np

def apply_timeseries_postprocessing(forecast, mean_bias, volatility_scale=1.0):
    """
    Applies Moment Matching (Mean and Variance correction) to a time series forecast.
    It calibrates both the central tendency (Bias) and the spread (Risk/Volatility).

    Args:
        forecast (pd.Series): The original biased forecast.
        mean_bias (float): The average error (Forecast - Actual) to subtract.
        volatility_scale (float): The ratio of (Actual_Std / Forecast_Std). 
                                  - 1.0 means no variance correction.
                                  - < 1.0 shrinks the spread (if model is too volatile).
                                  - > 1.0 expands the spread (if model is too confident).

    Returns:
        pd.Series: The calibrated forecast.
    """
    centered_forecast = forecast - mean_bias
 
    # New_Point = Mean + (Old_Point - Mean) * Scale
    series_mean = centered_forecast.mean()
    corrected = series_mean + (centered_forecast - series_mean) * volatility_scale

    return corrected

def apply_tabular_postprocessing(model, scaler, X_train, y_train, X_test, protected_cols):
    """
    Applies post-processing to a tabular regression model's predictions.
    Learns bias from training data to prevent data leakage.
    """
    numeric_features = X_train.select_dtypes(include=np.number).columns.tolist()
    X_train_scaled = scaler.transform(X_train[numeric_features])
    train_predictions = model.predict(X_train_scaled)
    
    train_df = X_train.copy()
    train_df['subgroup'] = train_df[protected_cols].astype(str).agg('_'.join, axis=1)
    train_df['error'] = train_predictions - y_train
    
    subgroup_bias_map = train_df.groupby('subgroup')['error'].mean()
    
    X_test_scaled = scaler.transform(X_test[numeric_features])
    unfair_predictions = model.predict(X_test_scaled)
    
    test_df = X_test.copy()
    test_df['subgroup'] = test_df[protected_cols].astype(str).agg('_'.join, axis=1)
    
    bias_correction = test_df['subgroup'].map(subgroup_bias_map).fillna(0)
    
    fair_predictions = unfair_predictions - bias_correction
    
    return fair_predictions.values