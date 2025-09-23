import mlflow
import mlflow.sklearn
from sklearn.datasets import load_wine
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import os
import joblib
import dagshub

# ✅ Initialize DagsHub tracking
dagshub.init(
    repo_owner='shresthasoujan',
    repo_name='MLOPS_EXPERIMENT_WITH_MLFLOW',
    mlflow=True
)

# Set MLflow tracking URI to DagsHub
mlflow.set_tracking_uri("https://dagshub.com/shresthasoujan/MLOPS_EXPERIMENT_WITH_MLFLOW.mlflow")

# Load dataset
wine = load_wine()
X, y = wine.data, wine.target

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.10, random_state=42
)

# Define RF params
max_depth = 8
n_estimators = 5

# Create experiment
mlflow.set_experiment("YT-MLOPS-Exp2")

with mlflow.start_run():
    # Train model
    rf = RandomForestClassifier(max_depth=max_depth, n_estimators=n_estimators, random_state=42)
    rf.fit(X_train, y_train)

    # Evaluate
    y_pred = rf.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)

    # Log metrics & params
    mlflow.log_metric('accuracy', accuracy)
    mlflow.log_param('max_depth', max_depth)
    mlflow.log_param('n_estimators', n_estimators)

    # Confusion matrix plot
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(6,6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=wine.target_names,
                yticklabels=wine.target_names)
    plt.ylabel('Actual')
    plt.xlabel('Predicted')
    plt.title('Confusion Matrix')

    # Save & log plot
    plt.savefig("Confusion-matrix.png")
    mlflow.log_artifact("Confusion-matrix.png")

    # Log current script
    mlflow.log_artifact(__file__)

    # Save & log model manually (instead of log_model)
    model_path = "rf_model.pkl"
    joblib.dump(rf, model_path)
    mlflow.log_artifact(model_path, artifact_path="Random-Forest-Model")

    # Set run tags
    mlflow.set_tags({"Author": 'Vikash', "Project": "Wine Classification"})

    print("✅ Run completed. Accuracy:", accuracy)
