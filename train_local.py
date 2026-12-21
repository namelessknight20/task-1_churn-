from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "Telco-Customer-Churn.csv"
DATA_URL = "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv"
MODEL_PATH = BASE_DIR / "churn_model.joblib"


def load_and_clean_data() -> pd.DataFrame:
    """Load the IBM Telco Churn dataset and apply the notebook cleaning steps."""
    if DATA_PATH.exists():
        df = pd.read_csv(DATA_PATH)
    else:
        DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
        df = pd.read_csv(DATA_URL)
        df.to_csv(DATA_PATH, index=False)

    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df.loc[(df["tenure"] == 0) & (df["TotalCharges"].isna()), "TotalCharges"] = 0.0
    df = df.drop(columns=["customerID"], errors="ignore").drop_duplicates()

    for col in df.select_dtypes(include="object").columns:
        df[col] = df[col].str.strip()

    df = df.replace({"No internet service": "No", "No phone service": "No"})
    df["SeniorCitizen"] = (
        df["SeniorCitizen"]
        .map({0: "No", 1: "Yes", "0": "No", "1": "Yes"})
        .fillna(df["SeniorCitizen"])
    )

    service_columns = [
        "PhoneService",
        "MultipleLines",
        "OnlineSecurity",
        "OnlineBackup",
        "DeviceProtection",
        "TechSupport",
        "StreamingTV",
        "StreamingMovies",
    ]
    df["num_services"] = (df[service_columns] == "Yes").sum(axis=1)
    df["autopay"] = (
        df["PaymentMethod"]
        .isin(["Bank transfer (automatic)", "Credit card (automatic)"])
        .map({True: "Yes", False: "No"})
    )
    return df


def main() -> None:
    """Train the RandomForest churn pipeline and save it to churn_model.joblib."""
    df = load_and_clean_data()

    numeric = ["tenure", "MonthlyCharges", "TotalCharges", "num_services"]
    categorical = [col for col in df.columns if col not in numeric + ["Churn"]]

    x = df[numeric + categorical]
    y = (df["Churn"] == "Yes").astype(int)

    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.2, stratify=y, random_state=42
    )

    preprocessor = ColumnTransformer(
        [
            ("num", StandardScaler(), numeric),
            ("cat", OneHotEncoder(handle_unknown="ignore", drop="if_binary"), categorical),
        ]
    )

    pipe = Pipeline(
        [
            ("pre", preprocessor),
            (
                "clf",
                RandomForestClassifier(
                    n_estimators=300,
                    max_depth=8,
                    min_samples_leaf=5,
                    class_weight="balanced",
                    n_jobs=-1,
                    random_state=42,
                ),
            ),
        ]
    )

    pipe.fit(x_train, y_train)
    test_auc = roc_auc_score(y_test, pipe.predict_proba(x_test)[:, 1])
    joblib.dump(pipe, MODEL_PATH)
    print(f"Saved model to {MODEL_PATH} (Test ROC-AUC: {test_auc:.3f})")


if __name__ == "__main__":
    main()
