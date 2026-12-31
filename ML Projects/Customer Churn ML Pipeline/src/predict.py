import mlflow
import mlflow.sklearn
import pandas as pd

from mlflow.models import get_model_info
from src.tracking import TRACKING_URI


MODEL_NAME = "customer-churn-xgboost"
MODEL_VERSION = 1


def load_model():
    mlflow.set_tracking_uri(TRACKING_URI)

    model_uri = f"models:/{MODEL_NAME}/{MODEL_VERSION}"

    model = mlflow.sklearn.load_model(model_uri)

    metadata = get_model_info(model_uri).metadata
    threshold = float(metadata["decision_threshold"])

    return model, threshold


def predict_churn(model, threshold, customer_data):
    scores = model.predict_proba(customer_data)[:, 1]
    predictions = (scores >= threshold).astype(int)

    results = pd.DataFrame({
        "churn_score": scores,
        "prediction": predictions,
    })

    results["churn_status"] = results["prediction"].map({
        0: "No Churn",
        1: "Churn",
    })

    return results


if __name__ == "__main__":
    model, threshold = load_model()

    customer = pd.DataFrame([{
        "gender": "Male",
        "SeniorCitizen": 0,
        "Partner": "No",
        "Dependents": "No",
        "tenure": 3,
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": "Fiber optic",
        "OnlineSecurity": "No",
        "OnlineBackup": "No",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "Yes",
        "StreamingMovies": "Yes",
        "Contract": "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": 95.50,
        "TotalCharges": "286.50",
    }])

    result = predict_churn(model, threshold, customer)

    print(result.to_string(index=False))