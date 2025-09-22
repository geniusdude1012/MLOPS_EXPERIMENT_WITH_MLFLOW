import mlflow
import mlflow.sklearn
from sklearn.datasets import load_wine
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import os

import dagshub
dagshub.init(repo_owner='shresthasoujan', repo_name='MLOPS_EXPERIMENT_WITH_MLFLOW', mlflow=True)

# Set MLflow tracking URI to DagsHub
mlflow.set_tracking_uri("https://dagshub.com/shresthasoujan/MLOPS_EXPERIMENT_WITH_MLFLOW.mlflow")

# Load Wine dataset
wine = load_wine()
X, y = wine.data, wine.target

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.10, random_state=42)

# Define RF params
max_depth = 8
n_estimators = 5

# Create experiment
mlflow.set_experiment("YT-MLOPS-Exp2")

with mlflow.start_run():
    rf = RandomForestClassifier(max_depth=max_depth, n_estimators=n_estimators, random_state=42)
    rf.fit(X_train, y_train)

    y_pred = rf.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)

    mlflow.log_metric("accuracy", accuracy)
    mlflow.log_param("max_depth", max_depth)
    mlflow.log_param("n_estimators", n_estimators)

    # Save confusion matrix
    cm_path = "confusion-matrix.png"
    plt.savefig(cm_path)
    mlflow.log_artifact(cm_path)

    # Save this script too
    if os.path.exists(__file__):
        mlflow.log_artifact(__file__)

    # Save model locally, then log it as artifact
    model_path = "rf_model"
    mlflow.sklearn.save_model(rf, model_path)
    mlflow.log_artifact(model_path)

    print(f"✅ Run logged successfully. Accuracy = {accuracy}")
