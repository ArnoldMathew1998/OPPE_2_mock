import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn import metrics
import mlflow
import mlflow.sklearn
from mlflow.models import infer_signature
import joblib
import os
from datetime import datetime
import argparse
from google.cloud import storage


def upload_to_gcs(bucket_name, source_path, dest_blob):
    """Uploads a file to the specified GCS bucket."""
    client = storage.Client()
    bucket = client.bucket(bucket_name)
    blob = bucket.blob(dest_blob)
    blob.upload_from_filename(source_path)
    print(f"✅ Uploaded model to gs://{bucket_name}/{dest_blob}")


def train_model_from_poisoned_csv(max_depth: int, poison_percentage: int):
    """
    Loads POISONED CSV data, trains a model, and logs the
    experiment to MLflow.
    """

    print(f"--- Training Model using POISONED DATASET ({poison_percentage}%) ---")

    # -----------------------------------------------------------
    # 1. Load poisoned dataset
    # -----------------------------------------------------------
    if poison_percentage == 0:
        csv_path = "data/v0/transactions_2022.csv"
    else:
        csv_path = f"data/poisoned/poisoned_{poison_percentage}_percent.csv"

    print(f"📄 Loading dataset: {csv_path}")
    df = pd.read_csv(csv_path)

    # Ensure the dataset contains expected columns
    feature_cols = [
        'V1','V2','V3','V4','V5','V6','V7','V8','V9','V10','V11','V12','V13','V14',
        'V15','V16','V17','V18','V19','V20','V21','V22','V23','V24','V25','V26',
        'V27','V28','Amount'
    ]

    X = df[feature_cols]
    y = df["Class"]

    # -----------------------------------------------------------
    # 2. Train/Validation Split
    # -----------------------------------------------------------
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    # -----------------------------------------------------------
    # 3. Train Model
    # -----------------------------------------------------------
    params = {
        'class_weight': 'balanced',
        'max_depth': max_depth,
        'random_state': 42
    }

    mlflow.set_experiment("Stock_Fraud_Detection")
    with mlflow.start_run():
        
        # Log poisoning level
        mlflow.log_param("poison_percentage", poison_percentage)

        # Log Decision Tree parameters
        mlflow.log_params(params)

        model = DecisionTreeClassifier(**params)
        model.fit(X_train, y_train)

        preds = model.predict(X_val)

        # -----------------------------------------------------------
        # 4. Evaluation
        # -----------------------------------------------------------
        acc = metrics.accuracy_score(y_val, preds)
        prec = metrics.precision_score(y_val, preds, average="weighted", zero_division=0)
        rec = metrics.recall_score(y_val, preds, average="weighted", zero_division=0)
        f1 = metrics.f1_score(y_val, preds, average="weighted", zero_division=0)

        mlflow.log_metric("accuracy", acc)
        mlflow.log_metric("precision", prec)
        mlflow.log_metric("recall", rec)
        mlflow.log_metric("f1_score", f1)

        print(f"✅ Metrics: acc={acc:.3f}, prec={prec:.3f}, rec={rec:.3f}, f1={f1:.3f}")

        # -----------------------------------------------------------
        # 5. Log Model to MLflow
        # -----------------------------------------------------------
        signature = infer_signature(X_train, model.predict(X_train))

        mlflow.sklearn.log_model(
            sk_model=model,
            artifact_path="model",
            signature=signature,
            input_example=X_train.iloc[:5],
            registered_model_name="fraud-detection-poisoned-dt"
        )

        # -----------------------------------------------------------
        # 6. Save locally + Upload to GCS
        # -----------------------------------------------------------
        os.makedirs("artifacts", exist_ok=True)
        model_path = "artifacts/model.joblib"
        joblib.dump(model, model_path)
        print(f"💾 Model saved locally: {model_path}")

        upload_to_gcs("iitmbs-mlops-21f1000344", model_path, "my_models/model.joblib")


if __name__ == "__main__":
    mlflow.set_tracking_uri("http://127.0.0.1:8100")

    parser = argparse.ArgumentParser(description="Train Fraud Model on POISONED CSV")
    parser.add_argument("--max_depth", type=int, default=5, help="Max depth of Decision Tree")
    parser.add_argument("--poison_percentage", type=int, default=0,
                        help="Poisoning level: 0, 2, 8, 20")
    args = parser.parse_args()

    train_model_from_poisoned_csv(args.max_depth, args.poison_percentage)
