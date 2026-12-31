import mlflow

from src.data import PROJECT_ROOT

EXPERIMENT_NAME = "Customer Churn Prediction"
TRACKING_URI = f"sqlite:///{PROJECT_ROOT / 'mlflow.db'}"


def setup_mlflow():
    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)