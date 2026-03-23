import pandas as pd
from sklearn.model_selection import train_test_split


class Dataset:
    """Handles dataset management: target setup and random train-test splits."""

    def __init__(self, data: pd.DataFrame):
        self.data = data.copy()
        self.target_col = None
        self.train_x = None
        self.train_y = None
        self.test_x = None
        self.test_y = None

    def set_target(self, target_col: str):
        """Set target column for supervised learning."""
        if target_col not in self.data.columns:
            raise ValueError(f"Target column '{target_col}' not found in DataFrame.")
        self.target_col = target_col

    def set_random_split(self, test_size: float = 0.2, shuffle: bool = True, random_state: int = 0):
        """Split dataset into train/test subsets."""
        if self.target_col is None:
            raise ValueError("Target column not set. Call set_target() first.")

        X = self.data.drop(columns=[self.target_col])
        y = self.data[self.target_col]

        self.train_x, self.test_x, self.train_y, self.test_y = train_test_split(
            X, y, test_size=test_size, shuffle=shuffle, random_state=random_state
        )

        # reset indices for convenience
        for attr in ('train_x', 'test_x', 'train_y', 'test_y'):
            obj = getattr(self, attr)
            if obj is not None and hasattr(obj, 'reset_index'):
                obj.reset_index(drop=True, inplace=True)
