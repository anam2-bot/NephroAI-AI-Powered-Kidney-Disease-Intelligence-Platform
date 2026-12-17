import os
import json
import time
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from styles.theme import apply_nephro_theme
from components.kidney_3d import render_3d_kidney_explorer

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_CANDIDATES = [
    os.path.join(BASE_DIR, "data", "kidney_disease.csv"),
    os.path.join(BASE_DIR, "data", "ckd_dataset.csv"),
    os.path.join(BASE_DIR, "kidney_disease.csv"),
]
DEFAULT_MODEL_PATH = os.path.join(BASE_DIR, "models", "best_ckd_model.joblib")
DEFAULT_ALL_MODELS_PATH = os.path.join(BASE_DIR, "models", "all_ckd_models.joblib")
DEFAULT_METRICS_PATH = os.path.join(BASE_DIR, "models", "metrics.json")
FEATURE_COLS = ["age", "bp", "bgr", "bu", "sc", "sod", "pot", "hemo", "al", "htn", "dm"]

NAV_SECTIONS = {
    "CORE WORKSPACE": [
        ("Home", "🏠"),
        ("CKD Prediction", "🩺"),
        ("Patient Assessment", "📋"),
    ],
    "AI & ANALYTICS": [
        ("AI Explainability", "🧠"),
        ("Analytics Dashboard", "📊"),
        ("Model Comparison", "⚖️"),
        ("What-If Simulator", "🎛️"),
    ],
    "DATA & OPERATIONS": [
        ("Dataset Explorer", "🗂️"),
        ("Model Monitoring", "📡"),
        ("Reports", "📄"),
        ("Settings", "⚙️"),
    ],
}

st.set_page_config(page_title="NephroAI – Kidney Edition", page_icon="🩺", layout="wide")

if "dark_mode" not in st.session_state:
    st.session_state.dark_mode = False
if "active_page" not in st.session_state:
    st.session_state.active_page = "Home"

@st.cache_data
def import_bundled_dataset():
    for path in DATA_CANDIDATES:
        if os.path.exists(path):
            return pd.read_csv(path), os.path.relpath(path, BASE_DIR)
    return None, None

def train_local_models(df: pd.DataFrame):
    X = df[FEATURE_COLS].copy()
    X["htn"] = (X["htn"].astype(str).str.lower() == "yes").astype(int)
    X["dm"] = (X["dm"].astype(str).str.lower() == "yes").astype(int)
    y = (df["classification"].astype(str).str.lower() == "ckd").astype(int)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    candidates = {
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
    accuracies = {}
    best_name, best_acc, best_pipe = None, -1.0, None
    for name, pipe in candidates.items():
        pipe.fit(X_train, y_train)
        acc = float(accuracy_score(y_test, pipe.predict(X_test)))
        accuracies[name] = round(acc * 100, 2)
        if acc > best_acc:
            best_acc, best_name, best_pipe = acc, name, pipe

    meta = {
        "dataset_records": int(len(df)),
        "dataset_columns": int(len(df.columns)),
        "trained_models_count": len(candidates),
        "best_model_name": best_name,
        "best_model_accuracy_pct": round(best_acc * 100, 2),
        "model_accuracies_pct": accuracies,
        "feature_cols": FEATURE_COLS,
    }
    return best_pipe, candidates, meta

@st.cache_resource
def load_trained_models(fallback_df: pd.DataFrame | None):
    meta = {}
    if os.path.exists(DEFAULT_METRICS_PATH):
        try:
            with open(DEFAULT_METRICS_PATH, "r", encoding="utf-8") as f:
                meta = json.load(f)
        except Exception:
            meta = {}
    try:
        best_m = joblib.load(DEFAULT_MODEL_PATH) if os.path.exists(DEFAULT_MODEL_PATH) else None
        all_m = joblib.load(DEFAULT_ALL_MODELS_PATH) if os.path.exists(DEFAULT_ALL_MODELS_PATH) else {}
        if best_m is not None and all_m:
            return best_m, all_m, meta
    except Exception:
        pass

    # Seamless fallback: train using local scikit-learn version if pickle was created on another sklearn version
    if isinstance(fallback_df, pd.DataFrame) and len(fallback_df) > 10:
        return train_local_models(fallback_df)
    return None, {}, meta

bundled_df, bundled_path = import_bundled_dataset()
if "dataset_df" not in st.session_state and bundled_df is not None:
    st.session_state.dataset_df = bundled_df
    st.session_state.dataset_source = bundled_path

best_model, all_models, model_meta = load_trained_models(st.session_state.get("dataset_df"))
apply_nephro_theme(dark_mode=st.session_state.dark_mode)

def predict_ckd_row(record: dict, model_obj):
    row = pd.DataFrame([{
        "age": float(record["age"]),
        "bp": float(record["bp"]),
        "bgr": float(record["bgr"]),
        "bu": float(record["bu"]),
        "sc": float(record["sc"]),
        "sod": float(record["sod"]),
        "pot": float(record["pot"]),
        "hemo": float(record["hemo"]),
        "al": int(record["al"]),
        "htn": 1 if str(record["htn"]).lower() in ("yes", "1", "true") else 0,
        "dm": 1 if str(record["dm"]).lower() in ("yes", "1", "true") else 0,
    }])
    t0 = time.perf_counter()
    pred_class = int(model_obj.predict(row)[0])
    prob_ckd = float(model_obj.predict_proba(row)[0][1]) if hasattr(model_obj, "predict_proba") else float(pred_class)
    latency_ms = round((time.perf_counter() - t0) * 1000, 2)
    return pred_class, prob_ckd, latency_ms

def get_real_metrics():
    df = st.session_state.get("dataset_df")
    records = f"{len(df):,}" if isinstance(df, pd.DataFrame) else "No Dataset"
    num_models = str(len(all_models)) if all_models else ("1" if best_model is not None else "0")
    acc_val = model_meta.get("best_model_accuracy_pct")
    acc_str = f"{acc_val:.1f}%" if isinstance(acc_val, (int, float)) else "Not Evaluated"
    lat_str = st.session_state.get("last_latency_ms", "Ready")
    return {
        "dataset_records": records,
        "trained_models": num_models,
        "model_accuracy": acc_str,
        "avg_latency_ms": lat_str,
    }

with st.sidebar:
    st.markdown(
        """
        <div class="brand-card">
            <div style="font-size:1.25rem; font-weight:700; font-family:'Space Grotesk',sans-serif;">🩺 NephroAI</div>
            <div style="font-size:0.78rem; opacity:0.88;">CKD Risk Intelligence • Kidney Edition</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    if isinstance(st.session_state.get("dataset_df"), pd.DataFrame):
        st.caption(f"Dataset loaded: `{st.session_state.get('dataset_source', 'data/kidney_disease.csv')}` ({len(st.session_state.dataset_df)} rows)")
    search_q = st.text_input("Search", placeholder="🔍 Filter workspace pages...", label_visibility="collapsed")
    st.session_state.dark_mode = st.toggle("Dark Burgundy Mode", value=st.session_state.dark_mode)

    for section_title, items in NAV_SECTIONS.items():
        visible_items = [(name, icon) for name, icon in items if not search_q or search_q.lower() in name.lower()]
        if not visible_items:
            continue
        st.markdown(f'<div class="nav-section-label">{section_title}</div>', unsafe_allow_html=True)
        for name, icon in visible_items:
            is_active = st.session_state.active_page == name
            if st.button(
                f"{icon}  {name}",
                key=f"nav_{name}",
                use_container_width=True,
                type="primary" if is_active else "secondary",
            ):
                st.session_state.active_page = name
                st.rerun()

page = st.session_state.active_page

if page == "Home":
    col_hero, col_3d = st.columns([1.0, 1.32], gap="large")
    with col_hero:
        st.markdown('<span class="teal-badge">KIDNEY EDITION • DATASET & ML MODELS IMPORTED</span>', unsafe_allow_html=True)
        st.markdown("## Precision Chronic Kidney Disease Risk Intelligence")
        st.write(
            "Pre-loaded with a 400-patient, 25-column CKD clinical dataset (`data/kidney_disease.csv`) and "
            "three trained ML classifiers for instant risk prediction and 3D anatomical exploration."
        )
        b1, b2, b3 = st.columns(3)
        if b1.button("Start Prediction", use_container_width=True):
            st.session_state.active_page = "CKD Prediction"
            st.rerun()
        if b2.button("Analyze Patient Data", use_container_width=True):
            st.session_state.active_page = "Patient Assessment"
            st.rerun()
        if b3.button("Understand AI Insights", use_container_width=True):
            st.session_state.active_page = "AI Explainability"
            st.rerun()

    with col_3d:
        render_3d_kidney_explorer(height=555)

    st.markdown("<div style='height:0.5rem'></div>", unsafe_allow_html=True)
    m = get_real_metrics()
    c1, c2, c3, c4 = st.columns(4)
    for col, label, val in [
        (c1, "Dataset Records", m["dataset_records"]),
        (c2, "Trained ML Models", m["trained_models"]),
        (c3, "Actual Model Accuracy", m["model_accuracy"]),
        (c4, "Prediction Processing Time", m["avg_latency_ms"]),
    ]:
        col.markdown(
            f'<div class="glass-card"><div class="kpi-label">{label}</div><div class="kpi-value">{val}</div></div>',
            unsafe_allow_html=True,
        )

elif page == "CKD Prediction":
    st.markdown("## CKD Clinical Prediction")
    st.info("Research & educational decision-support output only — not a medical diagnosis.")

    df = st.session_state.get("dataset_df")
    if isinstance(df, pd.DataFrame) and len(df) > 0:
        sample_idx = st.selectbox(
            "Quick-Fill from Imported Dataset Record (optional)",
            options=["Manual Entry"] + [f"Patient #{i+1} ({df.loc[i, 'classification']})" for i in range(min(25, len(df)))],
        )
        if sample_idx != "Manual Entry":
            idx_num = int(sample_idx.split("#")[1].split(" ")[0]) - 1
            defaults = df.iloc[idx_num].to_dict()
        else:
            defaults = {"age": 62, "bp": 95.0, "bgr": 210.0, "bu": 92.0, "sc": 3.4, "hemo": 9.8, "sod": 132.0, "pot": 5.4, "al": 3, "htn": "yes", "dm": "yes"}
    else:
        defaults = {"age": 62, "bp": 95.0, "bgr": 210.0, "bu": 92.0, "sc": 3.4, "hemo": 9.8, "sod": 132.0, "pot": 5.4, "al": 3, "htn": "yes", "dm": "yes"}

    model_choices = list(all_models.keys()) if all_models else (["Default CKD Model"] if best_model else [])
    selected_model_name = st.selectbox("Select Trained Model", model_choices) if model_choices else None
    active_model = all_models.get(selected_model_name, best_model) if selected_model_name else best_model

    with st.form("ckd_form"):
        d1, d2, d3 = st.columns(3)
        age = d1.number_input("Age (years)", min_value=1, max_value=120, value=int(defaults["age"]))
        bp = d2.number_input("Blood Pressure (mm/Hg)", min_value=40.0, max_value=240.0, value=float(defaults["bp"]))
        bgr = d3.number_input("Blood Glucose Random (mgs/dL)", min_value=20.0, max_value=600.0, value=float(defaults["bgr"]))

        r1, r2, r3 = st.columns(3)
        bu = r1.number_input("Blood Urea (mgs/dL)", min_value=1.0, max_value=400.0, value=float(defaults["bu"]))
        sc = r2.number_input("Serum Creatinine (mgs/dL)", min_value=0.1, max_value=30.0, value=float(defaults["sc"]))
        hemo = r3.number_input("Hemoglobin (gms)", min_value=2.0, max_value=25.0, value=float(defaults["hemo"]))

        e1, e2, e3 = st.columns(3)
        sod = e1.number_input("Sodium (mEq/L)", min_value=90.0, max_value=180.0, value=float(defaults["sod"]))
        pot = e2.number_input("Potassium (mEq/L)", min_value=1.5, max_value=12.0, value=float(defaults["pot"]))
        al_val = int(defaults["al"]) if int(defaults["al"]) in [0, 1, 2, 3, 4, 5] else 0
        al = e3.selectbox("Albumin Level", options=[0, 1, 2, 3, 4, 5], index=al_val)

        h1, h2 = st.columns(2)
        htn = h1.selectbox("Hypertension History", options=["Yes", "No"], index=0 if str(defaults["htn"]).lower() == "yes" else 1)
        dm = h2.selectbox("Diabetes Mellitus History", options=["Yes", "No"], index=0 if str(defaults["dm"]).lower() == "yes" else 1)

        submitted = st.form_submit_button("Run Risk Prediction")

    if submitted and active_model is not None:
        record = {
            "age": age, "bp": bp, "bgr": bgr, "bu": bu, "sc": sc,
            "sod": sod, "pot": pot, "hemo": hemo, "al": al, "htn": htn, "dm": dm
        }
        pred_class, prob_ckd, latency_ms = predict_ckd_row(record, active_model)
        st.session_state["last_latency_ms"] = f"{latency_ms} ms"
        label_text = "CKD Detected (Elevated Risk)" if pred_class == 1 else "No CKD Detected (Lower Risk)"
        st.success(f"Prediction: **{label_text}** — Estimated CKD Probability: **{prob_ckd * 100:.1f}%** ({latency_ms} ms)")
        st.progress(min(max(prob_ckd, 0.0), 1.0))

        report_payload = {
            "disclaimer": "Research/educational decision-support only; not a medical diagnosis.",
            "model": selected_model_name,
            "prediction": label_text,
            "ckd_probability": round(prob_ckd, 4),
            "inputs": record,
        }
        st.download_button(
            "Download Prediction Report (JSON)",
            data=json.dumps(report_payload, indent=2),
            file_name="nephroai_ckd_prediction.json",
            mime="application/json",
        )

elif page == "Patient Assessment":
    st.markdown("## Patient Assessment (Batch Dataset Scoring)")
    df = st.session_state.get("dataset_df")
    if isinstance(df, pd.DataFrame) and best_model is not None:
        scored = df.copy()
        X_batch = scored[FEATURE_COLS].copy()
        X_batch["htn"] = (X_batch["htn"].astype(str).str.lower() == "yes").astype(int)
        X_batch["dm"] = (X_batch["dm"].astype(str).str.lower() == "yes").astype(int)
        scored["predicted_ckd"] = np.where(best_model.predict(X_batch) == 1, "ckd", "notckd")
        if hasattr(best_model, "predict_proba"):
            scored["ckd_probability_pct"] = (best_model.predict_proba(X_batch)[:, 1] * 100).round(1)
        st.dataframe(scored.head(50), use_container_width=True)
        st.download_button(
            "Download Scored Patient Cohort (CSV)",
            data=scored.to_csv(index=False).encode("utf-8"),
            file_name="scored_ckd_cohort.csv",
            mime="text/csv",
        )

elif page == "AI Explainability":
    st.markdown("## AI Explainability (Feature Importance)")
    rf_pipe = all_models.get("Random Forest Classifier", best_model)
    if rf_pipe is not None and hasattr(rf_pipe.named_steps["clf"], "feature_importances_"):
        imps = rf_pipe.named_steps["clf"].feature_importances_
        imp_df = pd.DataFrame({"Biomarker": model_meta.get("feature_cols", FEATURE_COLS), "Importance": imps}).sort_values("Importance", ascending=False)
        st.bar_chart(imp_df.set_index("Biomarker"))
        st.dataframe(imp_df, use_container_width=True)

elif page == "Analytics Dashboard":
    st.markdown("## Analytics Dashboard")
    df = st.session_state.get("dataset_df")
    if isinstance(df, pd.DataFrame):
        c1, c2 = st.columns(2)
        c1.write("**Class Distribution (`classification`)**")
        c1.bar_chart(df["classification"].value_counts())
        c2.write("**Mean Biomarkers by Class**")
        c2.dataframe(df.groupby("classification")[["age", "bp", "bgr", "bu", "sc", "hemo"]].mean().round(2), use_container_width=True)

elif page == "Model Comparison":
    st.markdown("## Model Comparison")
    acc_map = model_meta.get("model_accuracies_pct", {})
    if acc_map:
        comp_df = pd.DataFrame([{"Model": k, "Holdout Accuracy (%)": v} for k, v in acc_map.items()])
        st.dataframe(comp_df, use_container_width=True)
        st.bar_chart(comp_df.set_index("Model"))

elif page == "Dataset Explorer":
    st.markdown("## Dataset Explorer")
    uploaded = st.file_uploader("Upload Custom CKD CSV (optional — bundled dataset is already imported)", type=["csv"])
    if uploaded is not None:
        st.session_state.dataset_df = pd.read_csv(uploaded)
        st.session_state.dataset_source = uploaded.name
        st.success(f"Imported `{uploaded.name}`.")

    df = st.session_state.get("dataset_df")
    if isinstance(df, pd.DataFrame):
        st.write(f"Imported Dataset: **`{st.session_state.get('dataset_source', 'data/kidney_disease.csv')}`** — **{len(df):,} records** × **{len(df.columns)} columns**")
        st.dataframe(df, use_container_width=True)
        st.download_button(
            "Download Imported Dataset (CSV)",
            data=df.to_csv(index=False).encode("utf-8"),
            file_name="kidney_disease.csv",
            mime="text/csv",
        )

else:
    st.markdown(f"## {page}")
    st.markdown(
        f'<div class="glass-card"><b>{page}</b> is connected to `{st.session_state.get("dataset_source", "data/kidney_disease.csv")}` and trained CKD pipelines.</div>',
        unsafe_allow_html=True,
    )
