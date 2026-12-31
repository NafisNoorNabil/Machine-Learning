import json

import mlflow
import numpy as np
import optuna

from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
)
from xgboost import XGBClassifier

from src.data import (
    PROJECT_ROOT,
    RANDOM_STATE,
    load_data,
    split_data,
)
from src.preprocessing import build_preprocessor
from src.tracking import setup_mlflow


CONFIG_PATH = PROJECT_ROOT / "configs" / "xgboost_tuning.json"

N_TRIALS = 30


def tune_model():
    setup_mlflow()

    # Load and split data
    df = load_data()
    train, val, _ = split_data(df)

    X_train = train.drop(columns="Churn")
    y_train = train["Churn"]

    X_val = val.drop(columns="Churn")
    y_val = val["Churn"]

    # Fit preprocessing on training data only
    preprocessor = build_preprocessor()

    X_train_processed = preprocessor.fit_transform(X_train)
    X_val_processed = preprocessor.transform(X_val)

    # Handle class imbalance
    scale_pos_weight = (
        (y_train == 0).sum() / (y_train == 1).sum()
    )

    fixed_params = {
        "random_state": RANDOM_STATE,
        "n_jobs": -1,
        "scale_pos_weight": scale_pos_weight,
        "eval_metric": "logloss",
    }

    # Optuna objective
    def objective(trial):
        params = {
            "n_estimators": trial.suggest_int(
                "n_estimators", 100, 600
            ),
            "learning_rate": trial.suggest_float(
                "learning_rate", 0.01, 0.2, log=True
            ),
            "max_depth": trial.suggest_int(
                "max_depth", 2, 6
            ),
            "subsample": trial.suggest_float(
                "subsample", 0.6, 1.0
            ),
            "colsample_bytree": trial.suggest_float(
                "colsample_bytree", 0.6, 1.0
            ),
            "min_child_weight": trial.suggest_int(
                "min_child_weight", 1, 10
            ),
            "gamma": trial.suggest_float(
                "gamma", 0, 5
            ),
            "reg_alpha": trial.suggest_float(
                "reg_alpha", 0, 5
            ),
            "reg_lambda": trial.suggest_float(
                "reg_lambda", 0.1, 10, log=True
            ),
        }

        model = XGBClassifier(**params, **fixed_params)

        model.fit(X_train_processed, y_train)

        scores = model.predict_proba(
            X_val_processed
        )[:, 1]

        ap = average_precision_score(y_val, scores)

        mlflow.log_metric(
            "trial_validation_ap",
            ap,
            step=trial.number,
        )

        return ap

    # Start the tuning experiment
    with mlflow.start_run(run_name="xgboost-optuna"):

        study = optuna.create_study(
            direction="maximize",
            sampler=optuna.samplers.TPESampler(
                seed=RANDOM_STATE
            ),
        )

        study.optimize(objective, n_trials=N_TRIALS)

        # Train using the best hyperparameters
        best_model = XGBClassifier(
            **study.best_params,
            **fixed_params,
        )

        best_model.fit(X_train_processed, y_train)

        scores = best_model.predict_proba(
            X_val_processed
        )[:, 1]

        # Select decision threshold
        thresholds = np.round(
            np.arange(0.10, 0.91, 0.05), 2
        )

        best_threshold = max(
            thresholds,
            key=lambda t: (
                f1_score(y_val, scores >= t),
                precision_score(
                    y_val, scores >= t, zero_division=0
                ),
            ),
        )

        # Save tuning configuration
        config = {
            "model_params": study.best_params,
            "threshold": float(best_threshold),
            "validation_ap": study.best_value,
        }

        CONFIG_PATH.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        with open(CONFIG_PATH, "w") as file:
            json.dump(config, file, indent=4)

        # Log final results to MLflow
        mlflow.log_params(study.best_params)
        mlflow.log_param("n_trials", N_TRIALS)
        mlflow.log_param("threshold", float(best_threshold))

        mlflow.log_metric(
            "best_validation_ap",
            study.best_value,
        )

        mlflow.log_artifact(str(CONFIG_PATH))

        # Display results
        print("Best parameters:", study.best_params)
        print("Best validation AP:", study.best_value)
        print("Best threshold:", best_threshold)
        print("Config saved to:", CONFIG_PATH)


if __name__ == "__main__":
    tune_model()
    