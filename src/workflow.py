def trigger_care_coordination(patient_id, risk_score):
    if risk_score > 0.8:
        print(f'ALERT: Patient {patient_id} flagged for post-discharge intervention.')