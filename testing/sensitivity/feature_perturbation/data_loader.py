import pandas as pd


def load_dataset(data):
    """
    Loads a CSV or DataFrame. Converts string-based dates. Removes non-numeric columns.

    Parameters:
        data (str or pd.DataFrame): Path to CSV file or in-memory DataFrame.

    Returns:
        df (pd.DataFrame): Cleaned DataFrame
        features (List[str]): List of usable numeric features
    """
    # Load data
    if isinstance(data, str):
        df = pd.read_csv(data)
    elif isinstance(data, pd.DataFrame):
        df = data.copy()
    else:
        raise ValueError(
            "Input must be a pandas DataFrame or a valid CSV file path.")

    # Convert date-like columns
    for col in df.columns:
        if df[col].dtype == object:
            try:
                parsed = pd.to_datetime(df[col], errors='coerce')
                if parsed.notnull().sum() > 0.9 * len(df):
                    df[col] = parsed
            except Exception:
                continue

    # Drop non-numeric columns (e.g., quarters like '2013 Q3')
    non_numeric = df.select_dtypes(
        exclude=["number", "datetime64[ns]"]).columns
    df = df.drop(columns=non_numeric)

    return df, df.columns.tolist()
