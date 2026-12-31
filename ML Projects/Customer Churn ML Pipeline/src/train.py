import hashlib

import mlflow

from sklearn.pipeline import Pipeline
from sklearn.metrics import average_precision_score, f1_score
from xgboost import XGBClassifier
import mlflow.sklearn

from mlflow.models import infer_signature
from src.data import PROJECT_ROOT

from src.data import load_data, split_data, RANDOM_STATE
from src.preprocessing import build_preprocessor


from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.data import DATA_PATH
from src.tracking import setup_mlflow

THRESHOLD = 0.60
MODEL_NAME = "customer-churn-xgboost"

MODEL_PARAMS = {
    "n_estimators": 296,
    "learning_rate": 0.038274149852131754,
    "max_depth": 2,
    "subsample": 0.6558873545521309,
    "colsample_bytree": 0.8260724494735301,
    "min_child_weight": 7,
    "gamma": 3.185739362922606,
    "reg_alpha": 4.507156149211946,
    "reg_lambda": 1.4236791358574956,
}

def train_model():
    setup_mlflow()

    df = load_data()
    train, val, test = split_data(df)

    X_train = train.drop(columns="Churn")
    y_train = train["Churn"]

    X_val = val.drop(columns="Churn")
    y_val = val["Churn"]

    scale_pos_weight = (
        (y_train == 0).sum() / (y_train == 1).sum()
    )

    model = XGBClassifier(
        **MODEL_PARAMS,
        random_state=RANDOM_STATE,
        scale_pos_weight=scale_pos_weight,
        eval_metric="logloss",
        n_jobs=-1,
    )

    pipeline = Pipeline([
        ("preprocessing", build_preprocessor()),
        ("classifier", model),
    ])

    with mlflow.start_run(run_name="xgboost-tuned"):

        # Log hyperparameters
        mlflow.log_params(MODEL_PARAMS)

        # Log training configuration
        mlflow.log_params({
            "model": "XGBoost",
            "threshold": THRESHOLD,
            "random_state": RANDOM_STATE,
            "scale_pos_weight": scale_pos_weight,
            "train_size": len(train),
            "validation_size": len(val),
            "test_size": len(test),
        })

        # Record dataset fingerprint
        mlflow.set_tag(
            "dataset_sha256",
            hashlib.sha256(DATA_PATH.read_bytes()).hexdigest(),
        )

        # Train the pipeline
        pipeline.fit(X_train, y_train)

        # Generate predictions
        scores = pipeline.predict_proba(X_val)[:, 1]
        predictions = (scores >= THRESHOLD).astype(int)

        # Calculate evaluation metrics
        metrics = {
            "val_accuracy": accuracy_score(y_val, predictions),
            "val_precision": precision_score(
                y_val, predictions, zero_division=0
            ),
            "val_recall": recall_score(
                y_val, predictions, zero_division=0
            ),
            "val_f1": f1_score(
                y_val, predictions, zero_division=0
            ),
            "val_roc_auc": roc_auc_score(y_val, scores),
            "val_average_precision": average_precision_score(
                y_val, scores
            ),
        }

        # Log metrics
        mlflow.log_metrics(metrics)
        
        # Create a sample model input
        input_example = X_train.drop(columns="customerID").head(5)

        # Define the model's input and output schema
        signature = infer_signature(
            input_example,
            pipeline.predict_proba(input_example),
        )

        # Save and register the complete pipeline
        model_info = mlflow.sklearn.log_model(
            sk_model=pipeline,
            name="churn-pipeline",
            registered_model_name=MODEL_NAME,
            signature=signature,
            input_example=input_example,
            code_paths=[str(PROJECT_ROOT / "src")],
            serialization_format="cloudpickle",
            pyfunc_predict_fn="predict_proba",
            metadata={
                "decision_threshold": THRESHOLD,
            },
        )

        print("Model URI:", model_info.model_uri)
        print("Registered model version:", model_info.registered_model_version)


        # Display metrics
        for name, value in metrics.items():
            print(f"{name}: {value:.4f}")

    return pipeline

if __name__ == "__main__":
    train_model()