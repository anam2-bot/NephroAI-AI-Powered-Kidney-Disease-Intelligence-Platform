import os
import json
import time
import warnings
from datetime import datetime, timezone
import numpy as np
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split, StratifiedKFold, RandomizedSearchCV, cross_val_score
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    brier_score_loss,
    confusion_matrix,
    roc_curve,
)

try:
    from xgboost import XGBClassifier
    HAS_XGBOOST = True
except Exception:
    HAS_XGBOOST = False

warnings.filterwarnings("ignore")

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_CANDIDATES = [
    os.path.join(BASE_DIR, "data", "kidney_disease.csv"),
    os.path.join(BASE_DIR, "data", "ckd_dataset.csv"),
    os.path.join(BASE_DIR, "kidney_disease.csv"),
]
BACKUP_V5_DIR = os.path.join(BASE_DIR, "backup_v5", "models")
MODELS_DIR = os.path.join(BASE_DIR, "models")
VERSIONS_DIR = os.path.join(MODELS_DIR, "versions")

V5_BEST_MODEL_PATH = os.path.join(MODELS_DIR, "best_ckd_model.joblib")
V5_ALL_MODELS_PATH = os.path.join(MODELS_DIR, "all_ckd_models.joblib")
V5_METRICS_PATH = os.path.join(MODELS_DIR, "v5_metrics.json")

ACTIVE_BUNDLE_PATH = os.path.join(MODELS_DIR, "active_ml_bundle.joblib")
ACTIVE_META_PATH = os.path.join(MODELS_DIR, "advanced_metrics.json")

V5_CORE_FEATURES = ["age", "bp", "bgr", "bu", "sc", "sod", "pot", "hemo", "al", "htn", "dm"]

NUMERIC_FEATURES = [
    "age", "bp", "sg", "al", "su", "bgr", "bu", "sc", "sod", "pot", "hemo", "pcv", "wc", "rc"
]
CATEGORICAL_FEATURES = [
    "rbc", "pc", "pcc", "ba", "htn", "dm", "cad", "appet", "pe", "ane"
]
ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

DEFAULT_CLINICAL_ROW = {
    "age": 54.0, "bp": 80.0, "sg": 1.015, "al": 1, "su": 0,
    "rbc": "normal", "pc": "normal", "pcc": "notpresent", "ba": "notpresent",
    "bgr": 135.0, "bu": 48.0, "sc": 1.6, "sod": 137.0, "pot": 4.6,
    "hemo": 12.2, "pcv": 37.0, "wc": 8200.0, "rc": 4.4,
    "htn": "yes", "dm": "no", "cad": "no", "appet": "good", "pe": "no", "ane": "no",
}


def resolve_dataset_path(csv_path: str | None = None) -> str:
    if csv_path and os.path.exists(csv_path):
        return csv_path
    for p in DATA_CANDIDATES:
        if os.path.exists(p):
            return p
    raise FileNotFoundError("CKD dataset CSV not found in expected data paths.")


def load_ckd_dataset(csv_path: str | None = None) -> pd.DataFrame:
    resolved = resolve_dataset_path(csv_path)
    df = pd.read_csv(resolved)
    df.columns = [c.strip() for c in df.columns]
    for col in NUMERIC_FEATURES:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    for col in CATEGORICAL_FEATURES:
        if col in df.columns:
            df[col] = df[col].astype(str).str.strip().str.lower().replace({"nan": np.nan, "?": np.nan, "none": np.nan})
    if "classification" in df.columns:
        df["classification"] = df["classification"].astype(str).str.strip().str.lower()
    return df


def normalize_patient_payload(payload: dict) -> pd.DataFrame:
    clean = DEFAULT_CLINICAL_ROW.copy()
    for k, v in payload.items():
        if k in clean and v is not None and str(v).strip() != "":
            clean[k] = v
    row = pd.DataFrame([clean])
    for col in NUMERIC_FEATURES:
        row[col] = pd.to_numeric(row[col], errors="coerce")
    for col in CATEGORICAL_FEATURES:
        val = str(row[col].iloc[0]).strip().lower()
        if val in ("1", "true", "yes", "y"):
            val = "yes"
        elif val in ("0", "false", "no", "n"):
            val = "no"
        row[col] = val
    return row[ALL_FEATURES]


def build_preprocessor() -> ColumnTransformer:
    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer(
        transformers=[
            ("num", num_pipe, NUMERIC_FEATURES),
            ("cat", cat_pipe, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )


def get_model_specs(random_state: int = 42):
    specs = {
        "Logistic Regression": (
            LogisticRegression(max_iter=1200, random_state=random_state),
            {"clf__C": [0.1, 0.5, 1.0, 2.5, 5.0]},
        ),
        "Random Forest": (
            RandomForestClassifier(random_state=random_state),
            {"clf__n_estimators": [120, 200], "clf__max_depth": [None, 6, 10], "clf__min_samples_split": [2, 4]},
        ),
        "Gradient Boosting": (
            GradientBoostingClassifier(random_state=random_state),
            {"clf__n_estimators": [100, 160], "clf__learning_rate": [0.05, 0.1], "clf__max_depth": [2, 3]},
        ),
    }
    if HAS_XGBOOST:
        specs["XGBoost"] = (
            XGBClassifier(random_state=random_state, eval_metric="logloss", n_jobs=1),
            {"clf__n_estimators": [100, 160], "clf__learning_rate": [0.05, 0.1], "clf__max_depth": [3, 4]},
        )
    else:
        specs["XGBoost (Boosted Gradient Fallback)"] = (
            GradientBoostingClassifier(subsample=0.85, random_state=random_state),
            {"clf__n_estimators": [120, 180], "clf__learning_rate": [0.05, 0.1], "clf__max_depth": [3]},
        )
    return specs


def ensure_v5_artifacts_present(df: pd.DataFrame | None = None):
    """
    Checks backup_v5/models first; if original V5 joblib files were absent in the archive,
    reproduces them cleanly on the documented V5 dataset and saves best_ckd_model.joblib & all_ckd_models.joblib.
    """
    os.makedirs(MODELS_DIR, exist_ok=True)
    if os.path.exists(BACKUP_V5_DIR):
        for fname in ["best_ckd_model.joblib", "all_ckd_models.joblib"]:
            src = os.path.join(BACKUP_V5_DIR, fname)
            dst = os.path.join(MODELS_DIR, fname)
            if os.path.exists(src) and not os.path.exists(dst):
                try:
                    _ = joblib.load(src)
                    import shutil
                    shutil.copy2(src, dst)
                except Exception:
                    pass

    if os.path.exists(V5_BEST_MODEL_PATH) and os.path.exists(V5_ALL_MODELS_PATH):
        try:
            b = joblib.load(V5_BEST_MODEL_PATH)
            a = joblib.load(V5_ALL_MODELS_PATH)
            if b is not None and isinstance(a, dict) and len(a) > 0:
                return b, a
        except Exception:
            pass

    if df is None:
        df = load_ckd_dataset()
    df_c = df.dropna(subset=["classification"]).copy()
    X = df_c[V5_CORE_FEATURES].copy()
    X["htn"] = pd.to_numeric((X["htn"].astype(str).str.lower() == "yes").astype(int), errors="coerce")
    X["dm"] = pd.to_numeric((X["dm"].astype(str).str.lower() == "yes").astype(int), errors="coerce")
    for c in ["age", "bp", "bgr", "bu", "sc", "sod", "pot", "hemo", "al"]:
        X[c] = pd.to_numeric(X[c], errors="coerce")
    y = (df_c["classification"].astype(str).str.lower() == "ckd").astype(int).values

    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.20, random_state=42, stratify=y)
    v5_models = {
        "Random Forest Classifier": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("clf", RandomForestClassifier(n_estimators=180, random_state=42)),
        ]),
        "Gradient Boosting Classifier": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("clf", GradientBoostingClassifier(random_state=42)),
        ]),
        "Logistic Regression": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, random_state=42)),
        ]),
    }
    best_name, best_acc, best_pipe = None, -1.0, None
    for name, pipe in v5_models.items():
        pipe.fit(X_tr, y_tr)
        acc = float(accuracy_score(y_te, pipe.predict(X_te)))
        if acc > best_acc:
            best_acc, best_name, best_pipe = acc, name, pipe

    joblib.dump(best_pipe, V5_BEST_MODEL_PATH)
    joblib.dump(v5_models, V5_ALL_MODELS_PATH)
    return best_pipe, v5_models


def train_and_evaluate_lab(
    df: pd.DataFrame | None = None,
    cv_folds: int = 5,
    tune_hyperparams: bool = True,
    use_feature_selection: bool = True,
    calibrate_probabilities: bool = True,
    random_state: int = 42,
):
    if df is None:
        df = load_ckd_dataset()

    ensure_v5_artifacts_present(df)

    df_clean = df.dropna(subset=["classification"]).copy()
    X = df_clean[ALL_FEATURES].copy()
    y = (df_clean["classification"] == "ckd").astype(int).values

    # Stratified split BEFORE any preprocessing to prevent data leakage
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=random_state, stratify=y
    )

    skf = StratifiedKFold(n_splits=max(2, min(int(cv_folds), 10)), shuffle=True, random_state=random_state)
    specs = get_model_specs(random_state=random_state)

    trained_models = {}
    metrics_report = {}
    best_name = None
    best_score = -1.0

    for name, (estimator, param_grid) in specs.items():
        steps = [("prep", build_preprocessor())]
        if use_feature_selection:
            steps.append(("select", SelectKBest(score_func=mutual_info_classif, k=18)))
        steps.append(("clf", estimator))
        base_pipe = Pipeline(steps)

        if tune_hyperparams and param_grid:
            n_iter = min(4, int(np.prod([len(v) for v in param_grid.values()])))
            search = RandomizedSearchCV(
                base_pipe,
                param_distributions=param_grid,
                n_iter=n_iter,
                cv=skf,
                scoring="roc_auc",
                random_state=random_state,
                n_jobs=1,
            )
            search.fit(X_train, y_train)
            fitted_pipe = search.best_estimator_
            best_params = search.best_params_
            cv_auc_mean = float(search.best_score_)
        else:
            cv_scores = cross_val_score(base_pipe, X_train, y_train, cv=skf, scoring="roc_auc", n_jobs=1)
            cv_auc_mean = float(np.mean(cv_scores))
            base_pipe.fit(X_train, y_train)
            fitted_pipe = base_pipe
            best_params = {}

        if calibrate_probabilities:
            final_model = CalibratedClassifierCV(fitted_pipe, method="sigmoid", cv=3)
            final_model.fit(X_train, y_train)
        else:
            final_model = fitted_pipe

        y_pred = final_model.predict(X_test)
        y_prob = final_model.predict_proba(X_test)[:, 1]

        cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
        tn, fp, fn, tp = [int(v) for v in cm.ravel()]
        sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        brier = float(brier_score_loss(y_test, y_prob))

        m = {
            "accuracy": round(float(accuracy_score(y_test, y_pred)) * 100, 2),
            "precision": round(float(precision_score(y_test, y_pred, zero_division=0)) * 100, 2),
            "recall": round(float(recall_score(y_test, y_pred, zero_division=0)) * 100, 2),
            "sensitivity": round(float(sensitivity) * 100, 2),
            "specificity": round(float(specificity) * 100, 2),
            "f1_score": round(float(f1_score(y_test, y_pred, zero_division=0)) * 100, 2),
            "roc_auc": round(float(roc_auc_score(y_test, y_prob)) * 100, 2),
            "cv_roc_auc": round(cv_auc_mean * 100, 2),
            "brier_score": round(brier, 4),
            "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
            "roc_curve": {
                "fpr": [round(float(x), 4) for x in fpr],
                "tpr": [round(float(x), 4) for x in tpr],
            },
            "best_params": {k: str(v) for k, v in best_params.items()},
            "calibrated": calibrate_probabilities,
        }
        trained_models[name] = final_model
        metrics_report[name] = m

        composite = (m["roc_auc"] + m["f1_score"]) / 2.0 - (brier * 10.0)
        if composite > best_score:
            best_score = composite
            best_name = name

    ref_medians = {col: float(X_train[col].median()) for col in NUMERIC_FEATURES}
    ref_stds = {col: float(X_train[col].std() or 1.0) for col in NUMERIC_FEATURES}
    ref_modes = {col: str(X_train[col].mode().iloc[0]) for col in CATEGORICAL_FEATURES}

    version_tag = datetime.now(timezone.utc).strftime("v%Y%m%d_%H%M%S")
    meta = {
        "version_tag": version_tag,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_rows": int(len(df_clean)),
        "feature_count": len(ALL_FEATURES),
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "cv_folds": int(cv_folds),
        "feature_selection_enabled": bool(use_feature_selection),
        "probability_calibration_enabled": bool(calibrate_probabilities),
        "xgboost_native": HAS_XGBOOST,
        "best_model_name": best_name,
        "models": metrics_report,
        "ref_medians": ref_medians,
        "ref_stds": ref_stds,
        "ref_modes": ref_modes,
    }

    os.makedirs(VERSIONS_DIR, exist_ok=True)
    bundle = {
        "models": trained_models,
        "meta": meta,
        "X_train_sample": X_train.head(60).copy(),
    }
    joblib.dump(bundle, ACTIVE_BUNDLE_PATH)
    joblib.dump(bundle, os.path.join(VERSIONS_DIR, f"nephroai_{version_tag}.joblib"))
    with open(ACTIVE_META_PATH, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    return bundle


def load_or_train_bundle():
    ensure_v5_artifacts_present()
    if os.path.exists(ACTIVE_BUNDLE_PATH):
        try:
            bundle = joblib.load(ACTIVE_BUNDLE_PATH)
            if isinstance(bundle, dict) and "models" in bundle and "meta" in bundle:
                return bundle
        except Exception:
            pass
    return train_and_evaluate_lab()


def predict_patient(payload: dict, model_name: str | None = None, bundle: dict | None = None):
    if bundle is None:
        bundle = load_or_train_bundle()
    models = bundle["models"]
    meta = bundle["meta"]
    chosen_name = model_name if model_name in models else meta["best_model_name"]
    model = models[chosen_name]
    row_df = normalize_patient_payload(payload)

    t0 = time.perf_counter()
    pred_int = int(model.predict(row_df)[0])
    prob_ckd = float(model.predict_proba(row_df)[0][1])
    latency_ms = round((time.perf_counter() - t0) * 1000, 2)

    if prob_ckd >= 0.70:
        risk_tier = "High Risk"
    elif prob_ckd >= 0.35:
        risk_tier = "Moderate Risk"
    else:
        risk_tier = "Low Risk"

    return {
        "model_name": chosen_name,
        "model_version": meta.get("version_tag", "v2.0"),
        "prediction_class": pred_int,
        "prediction_label": "CKD Detected" if pred_int == 1 else "No CKD Detected",
        "ckd_probability": round(prob_ckd, 4),
        "ckd_probability_pct": round(prob_ckd * 100, 2),
        "risk_tier": risk_tier,
        "latency_ms": latency_ms,
        "normalized_inputs": row_df.iloc[0].to_dict(),
    }
