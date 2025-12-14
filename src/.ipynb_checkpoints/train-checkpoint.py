import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn import metrics
import mlflow
import mlflow.sklearn
from mlflow.models import infer_signature
import joblib
import os
from feast import FeatureStore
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

def train_model_with_feast(max_depth: int):
    """
    Generates training data from Feast, trains a model, and logs the
    experiment to MLflow.
    """
    print("--- Training Model with Features from Feast ---")
    
    store = FeatureStore(repo_path="feature_repo")

    feature_names = [
        "transaction_features:V1", "transaction_features:V2",
        "transaction_features:V3", "transaction_features:V4",
        "transaction_features:V5", "transaction_features:V6",
        "transaction_features:V7", "transaction_features:V8",
        "transaction_features:V9", "transaction_features:V10",
        "transaction_features:V11", "transaction_features:V12",
        "transaction_features:V13", "transaction_features:V14",
        "transaction_features:V15", "transaction_features:V16",
        "transaction_features:V17", "transaction_features:V18",
        "transaction_features:V19", "transaction_features:V20",
        "transaction_features:V21", "transaction_features:V22",
        "transaction_features:V23", "transaction_features:V24",
        "transaction_features:V25", "transaction_features:V26",
        "transaction_features:V27", "transaction_features:V28",
        "transaction_features:Amount",
    ]

    raw_data = pd.read_parquet("data/transactions.parquet")
    entity_df = raw_data[["transaction_id", "event_timestamp", "Class"]]
    entity_df.loc[:, "event_timestamp"] = pd.to_datetime(entity_df["event_timestamp"])

    print("📡 Retrieving training data from Feast...")
    training_df = store.get_historical_features(
        entity_df=entity_df,
        features=feature_names,
    ).to_df()

    mlflow.set_experiment("Stock_Fraud_Detection")
    with mlflow.start_run():
        X = training_df.drop(columns=["transaction_id", "event_timestamp", "Class"])
        y = training_df["Class"]

        X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

        params = {'class_weight': 'balanced', 'max_depth': max_depth, 'random_state': 42}
        model = DecisionTreeClassifier(**params)
        model.fit(X_train, y_train)
        preds = model.predict(X_val)

        # ---------------- Evaluate ----------------
        acc = metrics.accuracy_score(y_val, preds)
        prec = metrics.precision_score(y_val, preds, average="weighted", zero_division=0)
        rec = metrics.recall_score(y_val, preds, average="weighted", zero_division=0)
        f1 = metrics.f1_score(y_val, preds, average="weighted", zero_division=0)

        # Log metrics
        mlflow.log_metric("accuracy", acc)
        mlflow.log_metric("precision", prec)
        mlflow.log_metric("recall", rec)
        mlflow.log_metric("f1_score", f1)

        print(f"✅ Metrics: acc={acc:.3f}, prec={prec:.3f}, rec={rec:.3f}, f1={f1:.3f}")

        mlflow.log_params(params)

        signature = infer_signature(X_train, model.predict(X_train))
        
        mlflow.sklearn.log_model(
            sk_model=model,
            artifact_path="model",
            signature=signature,
            input_example=X_train.iloc[:5],
            registered_model_name="fraud-detection-feast-dt"
        )

        os.makedirs("artifacts", exist_ok=True)
        model_path = "artifacts/model.joblib"
        joblib.dump(model, model_path)
        print(f"💾 Model saved locally: {model_path}")

        # Upload to GCS
        upload_to_gcs("oppe2mock", model_path, "my_models/model.joblib")

if __name__ == "__main__":
    mlflow.set_tracking_uri("http://34.132.115.15:8100/")
    parser = argparse.ArgumentParser(description="Train Fraud Detection Model with Feast Features")
    parser.add_argument("--max_depth", type=int, default=5, help="Maximum depth of the Decision Tree")
    args = parser.parse_args()
    train_model_with_feast(args.max_depth)