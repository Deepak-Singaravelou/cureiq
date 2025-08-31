import pandas as pd

def create_features(df):
    df = df.copy()
    df['age'] = pd.to_numeric(df['age'], errors='coerce')
    if 'target' in df.columns:
        df['target'] = pd.to_numeric(df['target'], errors='coerce')
        df = df.dropna(subset=['age', 'target'])
    else:
        df = df.dropna(subset=['age'])
    df['age_group'] = pd.cut(df['age'], bins=[0, 30, 60, 100], labels=['Young', 'Adult', 'Senior'])
    return df




def prepare_features_for_model(df):
    # Convert all object/string columns (including age_group) to one-hot encoded numerics
    df_numeric = pd.get_dummies(df)
    return df_numeric