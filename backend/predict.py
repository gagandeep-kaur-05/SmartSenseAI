import joblib
import pandas as pd
import os

# Load trained model
model_path = os.path.join("..", "ml", "models", "stress_model.pkl")
model = joblib.load(model_path)

# ONLY THESE FEATURES
FEATURES = [
    "anxiety_level",
    "self_esteem",
    "mental_health_history",
    "depression",
    "sleep_quality",
    "study_load",
    "future_career_concerns",
    "social_support",
    "peer_pressure",
    "bullying"
]

def predict_stress(data):

    input_data = {
        "anxiety_level": data["anxiety_level"],
        "self_esteem": data["self_esteem"],
        "mental_health_history": data["mental_health_history"],
        "depression": data["depression"],
        "sleep_quality": data["sleep_quality"],
        "study_load": data["study_load"],
        "future_career_concerns": data["future_career_concerns"],
        "social_support": data["social_support"],
        "peer_pressure": data["peer_pressure"],
        "bullying": data["bullying"]
    }

    input_df = pd.DataFrame([input_data])

    prediction = model.predict(input_df)[0]

    return int(prediction)