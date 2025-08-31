import pandas as pd
import pandas as pd

import pandas as pd

def load_heart_disease():
    column_names = [
        'age', 'sex', 'cp', 'trestbps', 'chol',
        'fbs', 'restecg', 'thalach', 'exang', 'oldpeak',
        'slope', 'ca', 'thal', 'target'
    ]
    main_df = pd.read_csv('data/raw/Heart_Disease_and_Hospitals.csv', header=None)
    if main_df.shape[1] > 14:
        main_df = main_df.iloc[:, -14:]
    main_df.columns = column_names

    uci_df = pd.read_csv('data/raw/processed.cleveland.data', header=None, names=column_names, na_values='?')
    uci_df = uci_df.dropna()
    df = pd.concat([main_df, uci_df], ignore_index=True)

    # Clean and engineer features here or just after this function
    df['age'] = pd.to_numeric(df['age'], errors='coerce')
    df['target'] = pd.to_numeric(df['target'], errors='coerce')
    df = df.dropna(subset=['age', 'target'])
    df['age_group'] = pd.cut(df['age'], bins=[0, 30, 60, 100], labels=['Young', 'Adult', 'Senior'])

    # Drop engineered feature NAs, if any
    df = df.dropna(subset=['age_group', 'target'])

    X = df.drop('target', axis=1)
    y = df['target']
    return X, y                 # <-- NOW you can do X, y = load_heart_disease()




def load_cms_example():
    # Returns a fixed dictionary mimicking what your frontend expects
    return {
        "average_cost": 26000,                # Average Medicare cost per readmission
        "readmission_rate": 0.198,            # 19.8% readmission rate
        "top_diagnoses": [
            "Heart Failure", "COPD", "Pneumonia"
        ],
        "diagnosis_data": [
            {"diagnosis": "Heart Failure", "count": 1200},
            {"diagnosis": "COPD", "count": 900},
            {"diagnosis": "Pneumonia", "count": 850},
            {"diagnosis": "Arrhythmia", "count": 540},
            {"diagnosis": "Sepsis", "count": 460}
        ],
        "state_readmit_map": [
            {"state": "TX", "rate": 0.21},
            {"state": "CA", "rate": 0.20},
            {"state": "NY", "rate": 0.205},
            {"state": "FL", "rate": 0.193}
        ],
        "last_updated": "2025-08-30T15:00:00Z"
    }



def load_mimic3():
    import pandas as pd
    # Either read from CSV, or create DataFrame from dict
    # For demo: return pd.read_csv("mimic_sample.csv")
    data = [
        {"id": 1, "age": 63, "gender": "M", "diagnosis": "Sepsis"},
        {"id": 2, "age": 71, "gender": "F", "diagnosis": "Heart Failure"},
        {"id": 3, "age": 54, "gender": "F", "diagnosis": "Pneumonia"},
        {"id": 4, "age": 67, "gender": "M", "diagnosis": "COPD"},
        {"id": 5, "age": 60, "gender": "M", "diagnosis": "Stroke"},
        {"id": 6, "age": 59, "gender": "F", "diagnosis": "Arrhythmia"},
        {"id": 7, "age": 78, "gender": "F", "diagnosis": "Sepsis"},
        {"id": 8, "age": 80, "gender": "M", "diagnosis": "Heart Failure"},
        {"id": 9, "age": 68, "gender": "M", "diagnosis": "COPD"},
        {"id": 10, "age": 65, "gender": "F", "diagnosis": "Pneumonia"}
    ]
    return pd.DataFrame(data)
