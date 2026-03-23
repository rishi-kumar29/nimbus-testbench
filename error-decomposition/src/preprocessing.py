import numpy as np

def infer_target_column(df):
    for c in ["target","label","y","outcome","default"]:
        if c in df.columns:
            return c
    return df.columns[-1]

def prepare_numeric_features(df, target, max_features):
    cols = (
        df.drop(columns=[target])
        .select_dtypes(include=[np.number])
        .columns.tolist()[:max_features]
    )
    X = df[cols].fillna(df[cols].median())
    return X, cols
