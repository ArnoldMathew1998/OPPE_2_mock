import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import LabelEncoder
from mlflow.models import infer_signature

import shap
import mlflow
import mlflow.sklearn

from fairlearn.metrics import demographic_parity_difference

SEED = 42
ARTIFACT_DIR = "artifacts"
os.makedirs(ARTIFACT_DIR, exist_ok=True)

# -------------------------
# 1) Load v0 dataset
# -------------------------
v0_path = "data/v0/transactions_2022.csv"
df_v0 = pd.read_csv(v0_path)

# -------------------------
# 2) Add synthetic sensitive attribute: location
# -------------------------
np.random.seed(SEED)
df_v0["location"] = np.random.choice(["Location_A", "Location_B"], size=len(df_v0))

# Label encode the sensitive attribute
le_location = LabelEncoder()
df_v0["location_encoded"] = le_location.fit_transform(df_v0["location"])

TARGET_COL = "Class"

# -------------------------
# 3) Prepare features + labels
# -------------------------
X_v0 = df_v0.drop(columns=["Time", TARGET_COL, "location"])  # keep only encoded version
y_v0 = df_v0[TARGET_COL].copy()

# Train/val split
X_train, X_val, y_train, y_val = train_test_split(
    X_v0, y_v0, test_size=0.2, random_state=SEED, stratify=y_v0
)

# Keep raw location for fairness metric
location_v0_val = df_v0.loc[X_val.index, "location"].reset_index(drop=True)
y_val = y_val.reset_index(drop=True)
X_val = X_val.reset_index(drop=True)

# -------------------------
# 4) Train Decision Tree
# -------------------------
model = DecisionTreeClassifier(
    max_depth=5,
    random_state=SEED,
    class_weight="balanced"
)

model.fit(X_train, y_train)

# -------------------------
# 5) Validation metrics
# -------------------------
y_val_pred = model.predict(X_val)

f1_v0 = f1_score(y_val, y_val_pred)
precision_v0 = precision_score(y_val, y_val_pred, zero_division=0)
recall_v0 = recall_score(y_val, y_val_pred, zero_division=0)

# -------------------------
# 6) SHAP explainability (beeswarm)
# -------------------------
X_val_sample = X_val.sample(1000, random_state=SEED)

# Unified SHAP API – works for any model
explainer = shap.Explainer(model.predict_proba, X_val_sample)

# SHAP values for positive class (index=1)
shap_values = explainer(X_val_sample)
shap_pos = shap_values[:, :, 1]   # instances × features

# Prepare shap.Explanation object
shap_exp = shap.Explanation(
    values=shap_pos.values,
    base_values=shap_pos.base_values,
    data=X_val_sample.values,
    feature_names=X_val_sample.columns,
)

shap_path = os.path.join(ARTIFACT_DIR, "shap_summary.png")

plt.figure(figsize=(10, 6))
shap.plots.beeswarm(shap_exp, show=False, max_display=30)
plt.savefig(shap_path, bbox_inches="tight", dpi=300)
plt.close()

# -------------------------
# 7) Fairness audit
# -------------------------
dpd = demographic_parity_difference(
    y_true=y_val,
    y_pred=y_val_pred,
    sensitive_features=location_v0_val
)

# -------------------------
# 8) MLflow logging
# -------------------------
mlflow.set_tracking_uri("http://127.0.0.1:8100")
mlflow.set_experiment("fraud_detection_explainability_fairness")

with mlflow.start_run(run_name="decision_tree_explain_fairness"):
    # Log params
    mlflow.log_param("model_type", "DecisionTree")
    mlflow.log_param("max_depth", 5)
    mlflow.log_param("class_weight", "balanced")
    mlflow.log_param("encoding", "label_encoding")
    mlflow.log_param("location_added", True)

    # Log metrics
    mlflow.log_metric("f1_v0_val", float(f1_v0))
    mlflow.log_metric("precision_v0_val", float(precision_v0))
    mlflow.log_metric("recall_v0_val", float(recall_v0))
    mlflow.log_metric("demographic_parity_difference", float(dpd))

    # Log SHAP plot
    mlflow.log_artifact(shap_path, artifact_path="explainability")

    # Log model
    signature = infer_signature(X_train, model.predict(X_train))
        
    mlflow.sklearn.log_model(
        sk_model=model,
        artifact_path="model",
        signature=signature,
        input_example=X_train.iloc[:5],
        registered_model_name="fraud-detection-location-dt"
    )

print("\nCompleted Explainability + Fairness workflow (Decision Tree).")
print("SHAP plot saved at:", shap_path)
print(f"F1 Score (v0): {f1_v0:.4f}")
print(f"Demographic Parity Difference: {dpd:.6f}")