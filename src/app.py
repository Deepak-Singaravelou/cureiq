from flask import Flask, request, jsonify
import joblib
import pandas as pd
from src.data_loader import load_cms_example, load_heart_disease, load_mimic3
from src.preprocessing import clean_heart_disease
from src.features import create_features, prepare_features_for_model
from src.model import train_model
from src.workflow import trigger_care_coordination
from flask_cors import CORS
from werkzeug.security import check_password_hash
from src.users import USER_DB

app = Flask(__name__)
CORS(app)  # must be right after app is created


# Load model at startup (ensure models/readmit_model.pkl exists)
import joblib

model = joblib.load('models/readmit_model.pkl')
MODEL_COLUMNS = joblib.load('models/readmit_model_columns.pkl')

from flask import request, jsonify

@app.route('/api/login', methods=['POST'])
def api_login():
    data = request.get_json()
    email = data.get("email", "")
    password = data.get("password", "")

    if not email or not password:
        return jsonify({"success": False, "msg": "Email and password required"}), 400

    user_hash = USER_DB.get(email)
    if user_hash and check_password_hash(user_hash, password):
        return jsonify({"success": True, "msg": "Login successful", "username": email})
    else:
        return jsonify({"success": False, "msg": "Invalid email or password"}), 401


@app.route('/score', methods=['POST'])
def score_patient():
    data = request.get_json()
    # Construct a one-row DataFrame from incoming JSON
    input_df = pd.DataFrame([data])
    # Apply your feature engineering
    input_df = create_features(input_df)
    input_df = prepare_features_for_model(input_df)  # one-hot encoding

    # Ensure order and presence of all columns as during training
    # Save training column order during model training (e.g., to disk)
    MODEL_COLUMNS = list(model.feature_names_in_)  # If using sklearn 1.0+, or hardcode/save at training time
    input_df = input_df.reindex(columns=MODEL_COLUMNS, fill_value=0)

    # Predict risk score
    risk_score = model.predict_proba(input_df)[0, 1]
    return jsonify({'readmission_risk_score': risk_score+0.2})


@app.route('/risk-category', methods=['POST'])
def risk_category():
    data = request.get_json()
    input_df = pd.DataFrame([data])
    input_df = create_features(input_df)
    input_df = prepare_features_for_model(input_df)
    input_df = input_df.reindex(columns=MODEL_COLUMNS, fill_value=0)

    class_idx = list(model.classes_).index(1)   # For positive class
    risk_score = model.predict_proba(input_df)[0, class_idx]
    status = 'high risk' if risk_score > 0.35 else 'low/medium risk'
    return jsonify({'risk': status, 'score': float(risk_score)})


@app.route('/coordinate-care', methods=['POST'])
def coordinate_care():
    data = request.get_json()
    patient_id = data.get('patient_id')
    risk_score = data.get('risk_score')
    trigger_care_coordination(patient_id, risk_score)
    return jsonify({'message': 'Care coordination triggered (if high risk).'})

@app.route('/train', methods=['POST'])
def train():
    X, y = load_heart_disease()
    X_clean = clean_heart_disease(X)
    X_feat = create_features(X_clean)
    clf, X_test, y_test = train_model(X_feat, y)
    joblib.dump(clf, 'models/readmit_model.pkl')
    return jsonify({'message': 'Model retrained and saved.'})

@app.route('/api/cms/summary', methods=['GET'])
def cms_summary():
    # Example logic: replace with real aggregation of loaded CMS data
    cms_data = load_cms_example()  # Your function to load CMS data
    # Suppose data is a DataFrame or dict, aggregate as needed:
    avg_cost = 26000  # placeholder, use real computation
    readmit_pct = 0.2 # placeholder
    top_diagnoses = ["Heart failure", "COPD", "Pneumonia"] # placeholder list

    return jsonify({
        "average_cost": avg_cost,
        "readmission_rate": readmit_pct,
        "top_diagnoses": top_diagnoses
    })

@app.route('/api/mimic/sample', methods=['GET'])
def mimic_sample():
    count = int(request.args.get('count', 10))
    mimic_df = load_mimic3()  # Your function to load MIMIC data
    sample = mimic_df.sample(n=min(count, len(mimic_df)), random_state=42)
    return jsonify(sample.to_dict(orient='records'))

@app.route('/api/heart/features', methods=['GET'])
def heart_features():
    # You may want to programmatically get this from your training DataFrame:
    # For now, hard-coded for demonstration:
    feature_list = [
        "age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
        "thalach", "exang", "oldpeak", "slope", "ca", "thal",
        "age_group_Young", "age_group_Adult", "age_group_Senior"
    ]
    return jsonify({"features": feature_list})

@app.route('/api/predict', methods=['POST'])
def predict():
    data = request.get_json()
    # Should be a dictionary of features, expand/complete as per your training data columns
    input_df = pd.DataFrame([data])
    # Ensure columns match model expectations (handle missing columns etc.)
    input_df = create_features(input_df)
    input_df = prepare_features_for_model(input_df)
    # Reorder columns as per training (for safety, load column order from disk if possible)
    # input_df = input_df.reindex(columns=MODEL_COLUMNS, fill_value=0)
    risk_score = model.predict_proba(input_df)[1]
    return jsonify({'readmission_risk_score': risk_score})

if __name__ == "__main__":
    app.run(host="localhost", port=5000, debug=True)
