import os
import joblib
import mlflow
import mlflow.sklearn
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from xgboost import XGBClassifier
from lightgbm import LGBMClassifier


# ==================================================
# CONFIG
# ==================================================

DATA_PATH = "data/loan_data.csv"
TARGET_COLUMN = "Default"

os.makedirs("artifacts", exist_ok=True)

# ==================================================
# LOAD DATA
# ==================================================

print("Loading dataset...")

df = pd.read_csv(DATA_PATH)

print(f"Dataset Shape: {df.shape}")

# ==================================================
# FEATURE / TARGET SPLIT
# ==================================================

X = df.drop(columns=["LoanID", TARGET_COLUMN])

y = df[TARGET_COLUMN]

# ==================================================
# AUTO DETECT CATEGORICAL COLUMNS
# ==================================================

categorical_cols = X.select_dtypes(
    include=["object"]
).columns.tolist()

numerical_cols = X.select_dtypes(
    exclude=["object"]
).columns.tolist()

print("\nCategorical Columns:")
print(categorical_cols)

print("\nNumerical Columns:")
print(numerical_cols)

# ==================================================
# PREPROCESSING
# ==================================================

preprocessor = ColumnTransformer(
    transformers=[
        (
            "categorical",
            OneHotEncoder(
                handle_unknown="ignore"
            ),
            categorical_cols
        )
    ],
    remainder="passthrough"
)

# ==================================================
# TRAIN TEST SPLIT
# ==================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# ==================================================
# MODELS
# ==================================================

models = {
    "logistic_regression": LogisticRegression(
        max_iter=3000
    ),

    "random_forest": RandomForestClassifier(
        n_estimators=300,
        random_state=42,
        n_jobs=-1
    ),

    "xgboost": XGBClassifier(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=6,
        random_state=42,
        eval_metric="logloss"
    ),

    "lightgbm": LGBMClassifier(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=6,
        random_state=42
    )
}

# ==================================================
# MLFLOW
# ==================================================

mlflow.set_experiment(
    "loan_default_prediction"
)

best_auc = 0
best_model = None
best_model_name = None

leaderboard = []

# ==================================================
# TRAIN LOOP
# ==================================================

for model_name, model in models.items():

    print(f"\nTraining: {model_name}")

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("model", model)
    ])

    with mlflow.start_run(run_name=model_name):

        pipeline.fit(
            X_train,
            y_train
        )

        predictions = pipeline.predict_proba(
            X_test
        )[:, 1]

        auc = roc_auc_score(
            y_test,
            predictions
        )

        mlflow.log_metric(
            "roc_auc",
            auc
        )

        mlflow.log_param(
            "model_name",
            model_name
        )

        mlflow.sklearn.log_model(
            pipeline,
            artifact_path="model"
        )

        leaderboard.append({
            "model": model_name,
            "roc_auc": auc
        })

        print(
            f"{model_name} ROC-AUC: {auc:.4f}"
        )

        if auc > best_auc:

            best_auc = auc
            best_model = pipeline
            best_model_name = model_name

# ==================================================
# SAVE LEADERBOARD
# ==================================================

leaderboard_df = pd.DataFrame(
    leaderboard
)

leaderboard_df = leaderboard_df.sort_values(
    by="roc_auc",
    ascending=False
)

leaderboard_df.to_csv(
    "artifacts/leaderboard.csv",
    index=False
)

# ==================================================
# SAVE CHAMPION MODEL
# ==================================================

joblib.dump(
    best_model,
    "artifacts/best_model.pkl"
)

print("\n================================")
print("TRAINING COMPLETE")
print("================================")

print(f"Champion Model: {best_model_name}")
print(f"Best ROC-AUC : {best_auc:.4f}")

print("\nLeaderboard:")
print(leaderboard_df)

print("\nSaved:")
print("artifacts/best_model.pkl")
print("artifacts/leaderboard.csv")