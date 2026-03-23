import pandas as pd
import numpy as np
import pmdarima as pm
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error, mean_absolute_error

try:
    import xgboost as xgb
except ImportError:
    xgb = None 

try:
    from keras.models import Sequential
    from keras.layers import Dense, LSTM, GRU, Dropout
    from keras.callbacks import EarlyStopping
except ImportError:
    pass

def create_sequences(X, y, time_steps=1):
    Xs, ys = [], []
    for i in range(len(X) - time_steps):
        v = X[i:(i + time_steps)]
        Xs.append(v)
        ys.append(y.iloc[i + time_steps])
    return np.array(Xs), np.array(ys)

def train_forecasting_model(df, feature_cols, target_col, protected_cols, date_col, model_type='ridge', time_steps=10):
    """
    Trains a specified model (Ridge, XGBoost, LSTM, GRU) and returns predictions.
    
    Args:
        model_type (str): 'ridge', 'xgboost', 'lstm', 'gru'
        time_steps (int): Lookback window for LSTM/GRU.
    """
    cols_to_keep = feature_cols + [target_col] + protected_cols + [date_col]
    model_df = df[cols_to_keep].copy()
    model_df = model_df.sort_values(date_col).dropna()
    
    X = model_df[feature_cols] 
    y = model_df[target_col]
    
    scaler = StandardScaler()
    X_scaled = pd.DataFrame(scaler.fit_transform(X), columns=X.columns, index=X.index)
    
    split_idx = int(len(model_df) * 0.7)
    
    if model_type in ['lstm', 'gru']:
        X_seq, y_seq = create_sequences(X_scaled.values, y, time_steps)
        
        dates_seq = model_df[date_col].iloc[time_steps:].values
        prot_seq = model_df[protected_cols].iloc[time_steps:].values
        
        train_size = int(len(X_seq) * 0.7)
        X_train, X_test = X_seq[:train_size], X_seq[train_size:]
        y_train, y_test = y_seq[:train_size], y_seq[train_size:]
        dates_test = dates_seq[train_size:]
        prot_test = prot_seq[train_size:]
        
        model = Sequential()
        if model_type == 'lstm':
            model.add(LSTM(50, activation='relu', input_shape=(X_train.shape[1], X_train.shape[2])))
        else:
            model.add(GRU(50, activation='relu', input_shape=(X_train.shape[1], X_train.shape[2])))
            
        model.add(Dropout(0.2))
        model.add(Dense(1))
        model.compile(optimizer='adam', loss='mse')
        
        es = EarlyStopping(monitor='loss', patience=5)
        model.fit(X_train, y_train, epochs=30, batch_size=32, verbose=0, callbacks=[es])
        
        predictions = model.predict(X_test).flatten()
        
        results_df = pd.DataFrame(prot_test, columns=protected_cols)
        results_df[date_col] = dates_test
        results_df[target_col] = y_test
        results_df['prediction'] = predictions
        
    else:
        X_train = X_scaled.iloc[:split_idx]
        X_test = X_scaled.iloc[split_idx:]
        y_train = y.iloc[:split_idx]
        y_test = y.iloc[split_idx:]
        
        if model_type == 'xgboost':
            if xgb is None: raise ImportError("XGBoost not installed.")
            model = xgb.XGBRegressor(objective='reg:squarederror', n_estimators=100)
        else:
            model = Ridge(alpha=1.0)
            
        model.fit(X_train, y_train)
        predictions = model.predict(X_test)
        
        results_df = model_df.iloc[split_idx:].copy()
        results_df['prediction'] = predictions

    results_df['subgroup'] = results_df[protected_cols].astype(str).agg('_'.join, axis=1)
    
    return model, scaler, results_df

def create_daily_timeseries(df, date_col, target_col, group_col, group_name):
    """
    Creates a daily time series of event counts.
    """
    subset_df = df[(df[group_col] == group_name)].copy()
    if subset_df[target_col].nunique() <= 2:
         subset_df = subset_df[subset_df[target_col] == 1]
         ts = subset_df.set_index(date_col).resample('D').size()
    else:
         ts = subset_df.set_index(date_col).resample('D')[target_col].sum()
    ts = ts.rename(f'{group_name}_metric').asfreq('D', fill_value=0)
    return ts

def run_arima_analysis(ts_data, train_frac=0.85):
    """
    Trains an auto_arima model.
    """
    train_size = int(len(ts_data) * train_frac)
    train, test = ts_data[0:train_size], ts_data[train_size:]
    model = pm.auto_arima(train, seasonal=True, m=7, suppress_warnings=True, stepwise=True, trace=False)
    fc, confint = model.predict(n_periods=len(test), return_conf_int=True)
    fc_series = pd.Series(fc, index=test.index)
    return {
        "model": model, "train_data": train, "test_data": test, "forecast": fc_series,
        "conf_int": confint, "mae": mean_absolute_error(test, fc_series),
        "bias_me": np.mean(fc_series - test)
    }

def calculate_fairness_metrics(results_df, date_col, pred_col='prediction', target_col='decile_score'):
    """
    Calculates fairness metrics.
    """
    df = results_df.copy()
    df['error'] = df[pred_col] - df[target_col]
    df['loss'] = df['error']**2
    ea_per_subgroup = df.groupby('subgroup')['error'].mean()
    avg_loss_per_subgroup = df.groupby('subgroup')['loss'].mean()
    subgroup_fairness_score = avg_loss_per_subgroup.max()
    instantaneous_fairness_score = df['loss'].max()
    mean_loss_per_time = df.groupby([date_col, 'subgroup'])['loss'].mean().unstack()
    pairwise_gap_series = mean_loss_per_time.max(axis=1) - mean_loss_per_time.min(axis=1)
    average_pg = pairwise_gap_series.mean()
    return {
        "Error Averages": ea_per_subgroup, "Subgroup Fairness (SF)": subgroup_fairness_score,
        "Instantaneous Fairness (IF)": instantaneous_fairness_score, "Pairwise Gap (PG)": average_pg,
        "Avg Loss per Subgroup": avg_loss_per_subgroup
    }