from src.data_loader import load_heart_disease
from src.preprocessing import clean_heart_disease
from src.features import create_features, prepare_features_for_model
from src.model import train_model
import joblib
import os

# Prepare the model directory
os.makedirs('models', exist_ok=True)

# Load and preprocess data
X, y = load_heart_disease()
X_clean = clean_heart_disease(X)
X_feat = create_features(X_clean)
X_numeric = prepare_features_for_model(X_feat)

# Save the feature/column order used for training
columns = list(X_numeric.columns)
joblib.dump(columns, 'models/readmit_model_columns.pkl')

# Train-test split and train model
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

X_train, X_test, y_train, y_test = train_test_split(
    X_numeric, y, stratify=y, test_size=0.2, random_state=42
)
clf = RandomForestClassifier(n_estimators=100, random_state=42)
clf.fit(X_train, y_train)
joblib.dump(clf, 'models/readmit_model.pkl')

print("Model and training columns saved in models/")
