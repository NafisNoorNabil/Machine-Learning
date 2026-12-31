from sklearn.pipeline import Pipeline
from sklearn.metrics import average_precision_score, f1_score
from xgboost import XGBClassifier

from src.data import load_data, split_data, RANDOM_STATE
from src.preprocessing import build_preprocessor


THRESHOLD = 0.60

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
    df = load_data()
    train, val, test = split_data(df)

    X_train = train.drop(columns="Churn")
    y_train = train["Churn"]

    X_val = val.drop(columns="Churn")
    y_val = val["Churn"]

    scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()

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

    pipeline.fit(X_train, y_train)

    scores = pipeline.predict_proba(X_val)[:, 1]
    predictions = (scores >= THRESHOLD).astype(int)

    print("Validation AP:", round(
        average_precision_score(y_val, scores), 3
    ))

    print("Validation F1:", round(
        f1_score(y_val, predictions), 3
    ))

    return pipeline


if __name__ == "__main__":
    train_model()