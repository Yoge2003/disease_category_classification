import pandas as pd
import os
from . import config

def load_raw_data():
    """Load raw dataset from CSV."""
    if not os.path.exists(config.RAW_DATA_PATH):
        raise FileNotFoundError(f"Raw data not found at {config.RAW_DATA_PATH}")
    return pd.read_csv(config.RAW_DATA_PATH)

def initial_clean(df):
    """
    Perform initial cleaning: handle duplicates and missing target/feature rows.
    """
    # Drop full duplicates
    df = df.drop_duplicates()
    
    # Drop rows where target or feature is missing
    df = df.dropna(subset=[config.TARGET_COL, config.FEATURE_COL])
    
    # Drop duplicate summaries (multi-center trials)
    df = df.drop_duplicates(subset=[config.FEATURE_COL])
    
    # Strip whitespace from string columns
    df[config.TARGET_COL] = df[config.TARGET_COL].str.strip()
    
    return df

def save_processed_data(df):
    """Save cleaned and processed data."""
    os.makedirs(os.path.dirname(config.PROCESSED_DATA_PATH), exist_ok=True)
    df.to_csv(config.PROCESSED_DATA_PATH, index=False)
    print(f"Processed data saved to {config.PROCESSED_DATA_PATH}")
