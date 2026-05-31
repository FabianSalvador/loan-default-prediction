import joblib
import pandas as pd

model = joblib.load(
    "artifacts/best_model.pkl"
)

def predict(data):

    df = pd.DataFrame([data])

    probability = model.predict_proba(df)[0][1]

    prediction = int(
        probability >= 0.5
    )

    return {
        "prediction": prediction,
        "default_probability": float(probability)
    }