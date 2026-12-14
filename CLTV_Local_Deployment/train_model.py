from pathlib import Path
import json
import warnings
import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, median_absolute_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "train_BRCpofr.csv"
MODEL_DIR = ROOT / "models"
OUTPUT_DIR = ROOT / "outputs"
MODEL_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)

TARGET = "cltv"
ID_COL = "id"

def load_and_clean(path=DATA_PATH):
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {path}\n"
            "Copy train_BRCpofr.csv into the project's data folder."
        )
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip()
    required = {ID_COL, TARGET}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Required columns missing: {sorted(missing)}")

    df = df.drop_duplicates().drop_duplicates(subset=[ID_COL], keep="first").copy()
    for col in df.select_dtypes(include=["object", "string"]).columns:
        df[col] = df[col].astype("string").str.strip()
        df[col] = df[col].replace(r"^\s*$", pd.NA, regex=True)

    df[TARGET] = pd.to_numeric(df[TARGET], errors="coerce")
    df = df.dropna(subset=[TARGET])
    df = df[df[TARGET] > 0].copy()
    if df.empty:
        raise ValueError("No rows remain after cleaning. Check the cltv target column.")
    return df

def build_pipeline(X, algorithm):
    numeric = X.select_dtypes(include=["number"]).columns.tolist()
    categorical = [c for c in X.columns if c not in numeric]

    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])
    prep = ColumnTransformer([
        ("num", numeric_pipe, numeric),
        ("cat", categorical_pipe, categorical)
    ], remainder="drop")

    regressor = Pipeline([
        ("preprocessor", prep),
        ("model", algorithm)
    ])
    return TransformedTargetRegressor(
        regressor=regressor,
        func=np.log1p,
        inverse_func=np.expm1
    )

def main():
    df = load_and_clean()
    X = df.drop(columns=[TARGET, ID_COL], errors="ignore")
    y = df[TARGET].astype(float)
    if X.shape[1] == 0:
        raise ValueError("No predictor columns found.")

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.20, random_state=42
    )

    models = {
        "Hist Gradient Boosting": HistGradientBoostingRegressor(
            max_iter=300, learning_rate=0.06, max_leaf_nodes=31,
            l2_regularization=1.0, random_state=42
        ),
        "Random Forest": RandomForestRegressor(
            n_estimators=300, min_samples_leaf=2, max_features=0.9,
            random_state=42, n_jobs=-1
        ),
        "Extra Trees": ExtraTreesRegressor(
            n_estimators=400, min_samples_leaf=2, max_features=0.9,
            random_state=42, n_jobs=-1
        )
    }

    results, fitted = [], {}
    for name, estimator in models.items():
        model = build_pipeline(X_train, estimator)
        print(f"Training {name}...")
        model.fit(X_train, y_train)
        pred = np.maximum(model.predict(X_val), 0)
        metrics = {
            "Model": name,
            "MAE": float(mean_absolute_error(y_val, pred)),
            "RMSE": float(np.sqrt(mean_squared_error(y_val, pred))),
            "R2": float(r2_score(y_val, pred)),
            "MedianAE": float(median_absolute_error(y_val, pred))
        }
        results.append(metrics)
        fitted[name] = model
        print(metrics)

    score_df = pd.DataFrame(results).sort_values("RMSE").reset_index(drop=True)
    best_name = score_df.loc[0, "Model"]
    best_model = build_pipeline(X, models[best_name])
    best_model.fit(X, y)

    joblib.dump(best_model, MODEL_DIR / "cltv_model.joblib")
    metadata = {
        "model_name": best_name,
        "feature_columns": X.columns.tolist(),
        "metrics": score_df.iloc[0].to_dict(),
        "training_rows": int(len(df)),
        "validation_rows": int(len(X_val)),
        "target": TARGET
    }
    (MODEL_DIR / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    score_df.to_csv(OUTPUT_DIR / "model_comparison.csv", index=False)

    val_pred = np.maximum(fitted[best_name].predict(X_val), 0)
    pd.DataFrame({
        "actual_cltv": y_val.to_numpy(),
        "predicted_cltv": val_pred,
        "error": y_val.to_numpy() - val_pred
    }).to_csv(OUTPUT_DIR / "validation_predictions.csv", index=False)

    print(f"\nBest model: {best_name}")
    print(f"Saved model to: {MODEL_DIR / 'cltv_model.joblib'}")
    print(f"Metrics saved to: {OUTPUT_DIR / 'model_comparison.csv'}")

if __name__ == "__main__":
    main()
