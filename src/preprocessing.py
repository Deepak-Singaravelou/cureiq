import pandas as pd

def clean_heart_disease(features):
    # Simple cleaning example
    features = features.dropna()
    return features

def clean_mimic(df):
    # Custom cleaning logic for MIMIC-III
    return df.replace('?', pd.NA).dropna()