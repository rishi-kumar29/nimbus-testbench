import pandas as pd
import numpy as np
import warnings
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
from tensorflow.keras.optimizers import Adam
from .base_model import TimeSeriesModelWrapper

# Suppress TensorFlow retracing warnings
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
import tensorflow as tf
tf.get_logger().setLevel('ERROR')
warnings.filterwarnings('ignore', category=UserWarning, module='tensorflow')

class LSTMWrapper(TimeSeriesModelWrapper):
    def __init__(self, n_steps=3, n_features=1, units=50, epochs=20, batch_size=32):
        super().__init__()
        self.n_steps = n_steps
        self.n_features = n_features
        self.units = units
        self.epochs = epochs
        self.batch_size = batch_size
        self._scaler_x = MinMaxScaler()
        self._scaler_y = MinMaxScaler()
        
    def _create_sequences(self, X: np.ndarray, y: np.ndarray) -> tuple:
        X_seq, y_seq = [], []
        for i in range(len(X) - self.n_steps):
            X_seq.append(X[i:i + self.n_steps])
            y_seq.append(y[i + self.n_steps])
        return np.array(X_seq), np.array(y_seq)
        
    def fit(self, X: pd.DataFrame, y: pd.Series) -> 'LSTMWrapper':
        X_scaled = self._scaler_x.fit_transform(X)
        y_scaled = self._scaler_y.fit_transform(y.values.reshape(-1, 1))
        
        X_seq, y_seq = self._create_sequences(X_scaled, y_scaled.flatten())
        
        if len(X_seq) == 0:
            self._last_error = "Insufficient data for sequence creation"
            return self
            
        model = Sequential([
            LSTM(self.units, activation='relu', 
                 input_shape=(self.n_steps, self.n_features)),
            Dense(1)
        ])
        model.compile(optimizer=Adam(), loss='mse')
        
        try:
            # Suppress TensorFlow warnings during training
            with warnings.catch_warnings():
                warnings.filterwarnings('ignore', category=UserWarning)
                model.fit(
                    X_seq, y_seq,
                    epochs=self.epochs,
                    batch_size=self.batch_size,
                    verbose=0
                )
            self._model = model
            self._fitted = True
        except Exception as e:
            self._last_error = str(e)
            self._fitted = False
            
        return self    
        
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if not self._fitted:
            return np.full(len(X), np.nan)
            
        try:
            X_scaled = self._scaler_x.transform(X)
            X_seq = np.array([
                X_scaled[i:i + self.n_steps] 
                for i in range(len(X_scaled) - self.n_steps + 1)
            ])
            
            if len(X_seq) == 0:
                return np.full(len(X), np.nan)
                
            # Suppress TensorFlow warnings during prediction
            with warnings.catch_warnings():
                warnings.filterwarnings('ignore', category=UserWarning)
                y_pred_scaled = self._model.predict(X_seq, verbose=0)
            y_pred = self._scaler_y.inverse_transform(y_pred_scaled)
            
            pred_index = X.index[self.n_steps - 1:]
            preds = pd.Series(y_pred.flatten(), index=pred_index)
            return preds.reindex(X.index, method='ffill').values
            
        except Exception as e:
            self._last_error = str(e)
            return np.full(len(X), np.nan)
    
    @property
    def model_params(self) -> dict:
        return {
            'n_steps': self.n_steps,
            'n_features': self.n_features,
            'units': self.units,
            'epochs': self.epochs,
            'batch_size': self.batch_size
        }
    
