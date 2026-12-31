import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder


BINARY_COLS = [
    "gender",
    "Partner",
    "Dependents",
    "PhoneService",
    "PaperlessBilling",
    "MultipleLines",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
]

CATEGORICAL_COLS = [
    "InternetService",
    "Contract",
    "PaymentMethod",
]

NUMERIC_COLS = [
    "SeniorCitizen",
    "tenure",
    "MonthlyCharges",
    "TotalCharges",
]


def prepare_features(data):
    X = data.drop(columns=["customerID"], errors="ignore").copy()

    X["TotalCharges"] = pd.to_numeric(
        X["TotalCharges"], errors="coerce"
    )

    X.loc[
        X["TotalCharges"].isna() & X["tenure"].eq(0),
        "TotalCharges",
    ] = 0

    for col in BINARY_COLS:
        X[col] = X[col].replace({
            "No internet service": "No",
            "No phone service": "No",
        })

        mapping = (
            {"Female": 0, "Male": 1}
            if col == "gender"
            else {"No": 0, "Yes": 1}
        )

        unknown = X[col].notna() & ~X[col].isin(mapping)

        if unknown.any():
            raise ValueError(f"Unexpected values in {col}")

        X[col] = X[col].map(mapping)

    return X


def build_preprocessor():
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(
            drop="first",
            handle_unknown="ignore",
            sparse_output=False,
        )),
    ])

    transformer = ColumnTransformer([
        ("numeric", SimpleImputer(strategy="median"), NUMERIC_COLS),
        ("binary", SimpleImputer(strategy="most_frequent"), BINARY_COLS),
        ("categorical", categorical_pipeline, CATEGORICAL_COLS),
    ], verbose_feature_names_out=False)

    transformer.set_output(transform="pandas")

    return Pipeline([
        ("prepare", FunctionTransformer(prepare_features, validate=False)),
        ("transform", transformer),
    ])