import pandas as pd
import numpy as np
import os
import sys

# Ensure project root is on sys.path when running this file directly
_CURRENT_DIR = os.path.dirname(__file__)
_PROJECT_ROOT = os.path.abspath(os.path.join(_CURRENT_DIR, "..", "..", ".."))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)


# import warnings
# from testing.time_series_robustness import (
#     ARIMAWrapper,
#     ARIMAXWrapper,
#     SARIMAWrapper,
#     ExponentialSmoothingWrapper,
#     LSTMWrapper,
#     ProphetWrapper,  # may be None if prophet not installed
#     OLSTimeSeriesWrapper,
#     TimeSeriesRobustnessTester,
# )

# from testing.time_series_robustness.testing import TimeSeriesRobustnessTester


# # Import models and tester from the package

# warnings.filterwarnings('ignore')

# # Create sample data


# def create_sample_data(n_periods=100):
#     dates = pd.date_range(start='2020-01-01', periods=n_periods, freq='D')
#     np.random.seed(42)

#     # Create target series with trend and seasonality
#     trend = np.linspace(0, 10, n_periods)
#     seasonality = 5 * np.sin(2 * np.pi * np.arange(n_periods) / 30)
#     noise = np.random.normal(0, 1, n_periods)
#     y = trend + seasonality + noise

#     # Create exogenous variables
#     X1 = np.random.normal(5, 2, n_periods)
#     X2 = np.random.normal(10, 3, n_periods)
#     X3 = np.random.normal(-2, 1, n_periods)

#     X = pd.DataFrame({
#         'X1': X1,
#         'X2': X2,
#         'X3': X3
#     }, index=dates)

#     y = pd.Series(y, index=dates)

#     return X, y


# # Create sample data
# X, y = create_sample_data(100)

# # Define models to test
# models = {
#     'ARIMA(1,0,0)': ARIMAWrapper(order=(1, 0, 0)),
#     'ARIMAX(1,0,0)': ARIMAXWrapper(order=(1, 0, 0)),
#     'SARIMA(1,0,0)(0,0,0,7)': SARIMAWrapper(order=(1, 0, 0), seasonal_order=(0, 0, 0, 7)),
#     'Exponential Smoothing': ExponentialSmoothingWrapper(trend='add'),
#     'LSTM': LSTMWrapper(n_steps=5, epochs=10),
#     'OLS': OLSTimeSeriesWrapper(fit_intercept=True)
# }

# # Add Prophet only if available
# if ProphetWrapper is not None:
#     models['Prophet'] = ProphetWrapper()

# # Run robustness tests
# results, avg_results, best_models = TimeSeriesRobustnessTester.run_models_and_compare(
#     models=models,
#     X=X,
#     y=y,
#     temporal_cv_splits=3,
#     missing_fracs=[0.1, 0.2],
#     metrics=['mae', 'rmse', 'r2'],
#     plot=True,
#     plot_metric='rmse'
# )

# print("All Results:")
# print(results.head())

# print("\nAverage Results:")
# print(avg_results)

# print("\nBest Models by Metric:")
# print(best_models)

import warnings
from testing.time_series_robustness import (
    ARIMAWrapper,
    ARIMAXWrapper,
    SARIMAWrapper,
    ExponentialSmoothingWrapper,
    LSTMWrapper,
    ProphetWrapper,  # may be None if prophet not installed
    OLSTimeSeriesWrapper,
    TimeSeriesRobustnessTester,
)

from testing.time_series_robustness.testing import TimeSeriesRobustnessTester

import pandas as pd
import numpy as np
import os
import sys

# Ensure project root is on sys.path when running this file directly
# _CURRENT_DIR = os.path.dirname(__file__)
# _PROJECT_ROOT = os.path.abspath(os.path.join(_CURRENT_DIR, "..", "..", ".."))
# if _PROJECT_ROOT not in sys.path:
#     sys.path.insert(0, _PROJECT_ROOT)

# Import models and tester from the package

warnings.filterwarnings('ignore')


df = pd.read_csv('testing/time_series_robustness_1/Time_series_Data - Sheet1.csv')


# Convert ‘Date’ column from ‘YYYY QX’ to datetime (map quarters to first month)   
 
def quarter_to_datetime(q):  
    year, quarter = q.split('Q')  
    month = {'1': 1, '2': 4, '3': 7, '4': 10}[quarter]  # Q1->Jan, Q2->Apr, etc.  
    return pd.Timestamp(year=int(year), month=month, day=1)  

df['Date'] = df['Date'].apply(quarter_to_datetime)  

# df["Period"] = pd.to_datetime(df["Period"], format="%d.%m.%Y")
# df["Date"] = pd.to_datetime(df["Date"], format="mixed", dayfirst=True)

# Set datetime index  
df = df.set_index('Date').sort_index() 

# Features and target    
X = df[['Nominal GDP growth']]  
y = df['Real GDP growth']

# Define models to test
models = {   
        "OLS": OLSTimeSeriesWrapper(fit_intercept=True),   
        "ARIMA": ARIMAWrapper(order=(1,1,1)),   
        "ARIMAX": ARIMAXWrapper(order=(1,1,1)),   
        "SARIMA": SARIMAWrapper(order=(1,1,1), seasonal_order=(1,1,1,4)),   
        "ETS": ExponentialSmoothingWrapper(trend='add', seasonal='add', seasonal_periods=4),   
        "LSTM": LSTMWrapper(n_steps=3, n_features=1, units=50, epochs=30, batch_size=16),   
}

# Add Prophet only if available
if ProphetWrapper is not None:
    models['Prophet'] = ProphetWrapper(seasonality_mode='additive', yearly_seasonality=True, changepoint_prior_scale=0.1)


# Run robustness tests
# Run all tests + comparisons   

results = TimeSeriesRobustnessTester.run_models_and_compare(
    models=models,
    X=X,
    y=y,
    temporal_cv_splits=4,
    missing_fracs=[0.05, 0.1, 0.15],
    metrics=['mae', 'rmse'],
    plot=True,
    plot_metric=['mae', 'rmse'],
)

print("All Results:")
print(results.head())

# print("\nAverage Results:")
# print(avg_results)


