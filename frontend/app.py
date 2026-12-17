import os
import json
import base64
import requests
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from styles.theme import apply_nephro_theme
from components.kidney_3d import render_3d_kidney_lab
from database.db import init_db, SessionLocal, Patient, PredictionHistory, ReportRecord
from ml.pipeline import (
    load_ckd_dataset,
    load_or_train_bundle,
    train_and_evaluate_lab,
    predict_patient,
    ALL_FEATURES,
    DEFAULT_CLINICAL_ROW,
    VERSIONS_DIR,
)
from ml.explainability import explain_patient, compute_global_importance
from reporting.exporter import (
    generate_prediction_pdf,
    export_prediction_json,
    export_prediction_csv,
)

API_BASE = os.getenv("NEPHROAI_API_URL", "http://127.0.0.1:8000")

st.set_page_config(
    page_title="NephroAI – Kidney Disease Intelligence Platform",
    page_icon="🩺",
    layout="wide",
)

init_db()

if "dark_mode" not in st.session_state:
    st.session_state.dark_mode = False
if "active_page" not in st.session_state:
    st.session_state.active_page = "Command Center"


@st.cache_data
def get_dataset_cached():
    return load_ckd_dataset()


@st.cache_resource
def get_bundle_cached():
    return load_or_train_bundle()


if "dataset_df" not in st.session_state:
    st.session_state.dataset_df = get_dataset_cached()

bundle = get_bundle_cached()
apply_nephro_theme(dark_mode=st.session_state.dark_mode)


def check_backend_online() -> bool:
    try:
        r = requests.get(f"{API_BASE}/api/health", timeout=1.5)
        return r.status_code == 200
    except Exception:
        return False


def call_predict_endpoint(payload_with_meta: dict, db):
    try:
        r = requests.post(f"{API_BASE}/api/predictions", json=payload_with_meta, timeout=5.0)
        if r.status_code in (200, 201):
            return r.json(), "FastAPI (/api/predictions)"
    except Exception:
        pass

    # Direct service fallback when FastAPI server process is not running separately
    from backend.services.clinical_service import create_prediction_and_history
    clean_payload = {k: v for k, v in payload_with_meta.items() if k not in ("patient_id", "patient_label", "model_name", "notes")}
    res = create_prediction_and_history(
        db=db,
        payload_dict=clean_payload,
        patient_id=payload_with_meta.get("patient_id"),
        model_name=payload_with_meta.get("model_name"),
        notes=payload_with_meta.get("notes", ""),
    )
    return res, "Local Clinical Service (DB Persisted)"


PAGES = [
    ("Command Center", "🏛️"),
    ("3D Kidney Lab", "🫀"),
    ("CKD Prediction", "🩺"),
    ("Patients & History", "👥"),
    ("ML Laboratory", "🧪"),
    ("Explainability (XAI)", "🧠"),
    ("What-If Simulator", "🎛️"),
    ("Analytics & Dataset", "📊"),
    ("Reports Center", "📄"),
]

backend_online = check_backend_online()

with st.sidebar:
    st.markdown(
        """
        <div class="brand-card">
            <div style="font-size:1.25rem; font-weight:700; font-family:'Space Grotesk',sans-serif;">🩺 NephroAI</div>
            <div style="font-size:0.78rem; opacity:0.9;">Kidney Disease Intelligence Platform</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.caption(f"Backend API: **{'Online' if backend_online else 'Local Service Mode'}** (`{API_BASE}`)")
    st.session_state.dark_mode = st.toggle("Dark Burgundy Mode", value=st.session_state.dark_mode)

    for label, icon in PAGES:
        active = st.session_state.active_page == label
        if st.button(f"{icon}  {label}", key=f"nav_{label}", use_container_width=True, type="primary" if active else "secondary"):
            st.session_state.active_page = label
            st.rerun()

page = st.session_state.active_page
db = SessionLocal()

try:
    if page == "Command Center":
        df = st.session_state.dataset_df
        meta = bundle["meta"]
        best_name = meta["best_model_name"]
        best_m = meta["models"][best_name]
        recent_preds = db.query(PredictionHistory).order_by(PredictionHistory.created_at.desc()).limit(8).all()

        c1, c2 = st.columns([1.0, 1.35], gap="large")
        with c1:
            st.markdown('<span class="teal-badge">NEPHROAI ENTERPRISE • FULL-STACK CLINICAL AI</span>', unsafe_allow_html=True)
            st.markdown("## AI-Powered Kidney Disease Intelligence Command Center")
            st.write(
                "Audited full-stack clinical AI platform combining FastAPI REST endpoints, SQLAlchemy database "
                "persistence, calibrated multi-model ML pipelines, SHAP/LIME biomarker explainability, ReportLab "
                "clinical reports, and an interactive Three.js 3D kidney explorer."
            )
            q1, q2, q3 = st.columns(3)
            if q1.button("Predict CKD Risk", use_container_width=True):
                st.session_state.active_page = "CKD Prediction"
                st.rerun()
            if q2.button("3D Kidney Lab", use_container_width=True):
                st.session_state.active_page = "3D Kidney Lab"
                st.rerun()
            if q3.button("ML Laboratory", use_container_width=True):
                st.session_state.active_page = "ML Laboratory"
                st.rerun()

        with c2:
            render_3d_kidney_lab(height=575)

        k1, k2, k3, k4 = st.columns(4)
        k1.markdown(f'<div class="glass-card"><div class="kpi-label">Dataset Records</div><div class="kpi-value">{len(df):,}</div></div>', unsafe_allow_html=True)
        k2.markdown(f'<div class="glass-card"><div class="kpi-label">Champion ROC-AUC</div><div class="kpi-value">{best_m["roc_auc"]:.1f}%</div></div>', unsafe_allow_html=True)
        k3.markdown(f'<div class="glass-card"><div class="kpi-label">Sensitivity & Specificity</div><div class="kpi-value">{best_m["sensitivity"]:.0f}% / {best_m["specificity"]:.0f}%</div></div>', unsafe_allow_html=True)
        k4.markdown(f'<div class="glass-card"><div class="kpi-label">Logged Predictions</div><div class="kpi-value">{db.query(PredictionHistory).count()}</div></div>', unsafe_allow_html=True)

        if recent_preds:
            st.markdown("### Recent Prediction History")
            st.dataframe(
                pd.DataFrame([
                    {
                        "ID": p.id,
                        "Model": p.model_name,
                        "Result": p.prediction_label,
                        "Probability (%)": round(p.ckd_probability * 100, 1),
                        "Risk Tier": p.risk_tier,
                        "Latency (ms)": p.latency_ms,
                    }
                    for p in recent_preds
                ]),
                use_container_width=True,
                hide_index=True,
            )

    elif page == "3D Kidney Lab":
        st.markdown("## Interactive 3D Kidney Anatomy & CKD Pathology Lab")
        render_3d_kidney_lab(height=585)

    elif page == "CKD Prediction":
        st.markdown("## Clinical CKD Prediction & Biomarker Assessment")
        st.info("Decision-support & research tool only — not a medical diagnosis.")

        df = st.session_state.dataset_df
        models_dict = bundle["models"]
        meta = bundle["meta"]
        patients = db.query(Patient).order_by(Patient.id.desc()).all()
        patient_opts = {"None (Ad-hoc Case)": None}
        for pt in patients:
            patient_opts[f"{pt.external_code} – {pt.full_name} (#{pt.id})"] = pt.id

        top1, top2, top3 = st.columns(3)
        selected_patient_key = top1.selectbox("Linked Patient Record", list(patient_opts.keys()))
        selected_model = top2.selectbox("Model", list(models_dict.keys()), index=list(models_dict.keys()).index(meta["best_model_name"]))
        preset = top3.selectbox("Dataset Preset", ["Default Clinical Profile"] + [f"Row #{i+1} ({df.loc[i, 'classification']})" for i in range(min(25, len(df)))])

        defaults = DEFAULT_CLINICAL_ROW.copy()
        if preset != "Default Clinical Profile":
            idx = int(preset.split("#")[1].split(" ")[0]) - 1
            for k in ALL_FEATURES:
                if k in df.columns and pd.notna(df.loc[idx, k]):
                    defaults[k] = df.loc[idx, k]

        with st.form("ckd_prediction_form"):
            c1, c2, c3, c4 = st.columns(4)
            age = c1.number_input("Age (years)", 1, 120, int(float(defaults["age"])))
            bp = c2.number_input("Blood Pressure (mm/Hg)", 40.0, 240.0, float(defaults["bp"]))
            bgr = c3.number_input("Blood Glucose (mg/dL)", 20.0, 600.0, float(defaults["bgr"]))
            bu = c4.number_input("Blood Urea (mg/dL)", 1.0, 450.0, float(defaults["bu"]))

            c5, c6, c7, c8 = st.columns(4)
            sc = c5.number_input("Serum Creatinine (mg/dL)", 0.1, 35.0, float(defaults["sc"]), step=0.1)
            hemo = c6.number_input("Hemoglobin (g/dL)", 2.0, 25.0, float(defaults["hemo"]), step=0.1)
            sod = c7.number_input("Sodium (mEq/L)", 90.0, 185.0, float(defaults["sod"]), step=0.5)
            pot = c8.number_input("Potassium (mEq/L)", 1.5, 12.0, float(defaults["pot"]), step=0.1)

            c9, c10, c11, c12 = st.columns(4)
            sg_opts = [1.005, 1.010, 1.015, 1.020, 1.025]
            sg_nearest = min(sg_opts, key=lambda x: abs(x - float(defaults["sg"])))
            sg = c9.selectbox("Specific Gravity", sg_opts, index=sg_opts.index(sg_nearest))
            al = c10.selectbox("Albumin", [0, 1, 2, 3, 4, 5], index=min(5, max(0, int(float(defaults["al"])))))
            su = c11.selectbox("Sugar", [0, 1, 2, 3, 4, 5], index=min(5, max(0, int(float(defaults["su"])))))
            pcv = c12.number_input("Packed Cell Volume", 10.0, 65.0, float(defaults["pcv"]))

            c13, c14, c15, c16 = st.columns(4)
            wc = c13.number_input("WBC Count", 1000.0, 40000.0, float(defaults["wc"]), step=100.0)
            rc = c14.number_input("RBC Count", 1.5, 8.5, float(defaults["rc"]), step=0.1)
            rbc = c15.selectbox("RBC", ["normal", "abnormal"], index=0 if str(defaults["rbc"]).lower() == "normal" else 1)
            pc = c16.selectbox("Pus Cells", ["normal", "abnormal"], index=0 if str(defaults["pc"]).lower() == "normal" else 1)

            c17, c18, c19, c20 = st.columns(4)
            htn = c17.selectbox("Hypertension", ["yes", "no"], index=0 if str(defaults["htn"]).lower() == "yes" else 1)
            dm = c18.selectbox("Diabetes", ["yes", "no"], index=0 if str(defaults["dm"]).lower() == "yes" else 1)
            cad = c19.selectbox("CAD", ["yes", "no"], index=0 if str(defaults["cad"]).lower() == "yes" else 1)
            appet = c20.selectbox("Appetite", ["good", "poor"], index=0 if str(defaults["appet"]).lower() == "good" else 1)

            c21, c22, c23, c24 = st.columns(4)
            pe = c21.selectbox("Pedal Edema", ["yes", "no"], index=0 if str(defaults["pe"]).lower() == "yes" else 1)
            ane = c22.selectbox("Anemia", ["yes", "no"], index=0 if str(defaults["ane"]).lower() == "yes" else 1)
            pcc = c23.selectbox("Pus Cell Clumps", ["notpresent", "present"], index=0 if str(defaults["pcc"]).lower() == "notpresent" else 1)
            ba = c24.selectbox("Bacteria", ["notpresent", "present"], index=0 if str(defaults["ba"]).lower() == "notpresent" else 1)

            go_btn = st.form_submit_button("Run Prediction", use_container_width=True)

        if go_btn:
            req_payload = {
                "patient_id": patient_opts[selected_patient_key],
                "patient_label": selected_patient_key,
                "model_name": selected_model,
                "age": age, "bp": bp, "sg": sg, "al": al, "su": su,
                "rbc": rbc, "pc": pc, "pcc": pcc, "ba": ba,
                "bgr": bgr, "bu": bu, "sc": sc, "sod": sod, "pot": pot,
                "hemo": hemo, "pcv": pcv, "wc": wc, "rc": rc,
                "htn": htn, "dm": dm, "cad": cad, "appet": appet, "pe": pe, "ane": ane,
            }
            res, source_used = call_predict_endpoint(req_payload, db)
            st.session_state["last_res"] = res
            st.session_state["last_source"] = source_used
            st.session_state["last_label"] = selected_patient_key

        if "last_res" in st.session_state:
            res = st.session_state["last_res"]
            st.caption(f"Executed via: **{st.session_state.get('last_source', '')}**")
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Prediction", res["prediction_label"])
            m2.metric("CKD Probability", f"{res['ckd_probability_pct']:.1f}%")
            m3.metric("Risk Tier", res["risk_tier"])
            m4.metric("Latency", f"{res['latency_ms']} ms")
            st.progress(min(max(float(res["ckd_probability"]), 0.0), 1.0))

            if res.get("top_drivers"):
                st.dataframe(pd.DataFrame(res["top_drivers"]), use_container_width=True, hide_index=True)

            lbl = st.session_state.get("last_label", "Clinical Case")
            d1, d2, d3 = st.columns(3)
            d1.download_button("Download PDF", data=generate_prediction_pdf(res, lbl), file_name="nephroai_report.pdf", mime="application/pdf", use_container_width=True)
            d2.download_button("Download JSON", data=export_prediction_json(res, lbl), file_name="nephroai_report.json", mime="application/json", use_container_width=True)
            d3.download_button("Download CSV", data=export_prediction_csv(res, lbl), file_name="nephroai_report.csv", mime="text/csv", use_container_width=True)

    elif page == "Patients & History":
        st.markdown("## Patient Registry & Longitudinal Prediction History")
        with st.form("create_patient_form"):
            p1, p2, p3, p4 = st.columns(4)
            ext_code = p1.text_input("Patient Code", placeholder="PT-1042")
            full_name = p2.text_input("Full Name", placeholder="Aarav Nair")
            p_age = p3.number_input("Age", 1, 120, 52)
            p_sex = p4.selectbox("Sex", ["male", "female", "other", "unspecified"])
            if st.form_submit_button("Register Patient"):
                if ext_code.strip() and full_name.strip():
                    from backend.services.clinical_service import create_patient_record
                    create_patient_record(db, ext_code.strip(), full_name.strip(), float(p_age), p_sex, "clinician")
                    st.success("Patient saved to database.")
                    st.rerun()

        pts = db.query(Patient).order_by(Patient.id.desc()).all()
        if pts:
            st.dataframe(
                pd.DataFrame([{"ID": x.id, "Code": x.external_code, "Name": x.full_name, "Age": x.age, "Sex": x.sex} for x in pts]),
                use_container_width=True,
                hide_index=True,
            )
            sel_id = st.selectbox("Inspect Patient History", [x.id for x in pts])
            hist = db.query(PredictionHistory).filter(PredictionHistory.patient_id == sel_id).order_by(PredictionHistory.created_at.desc()).all()
            if hist:
                st.dataframe(
                    pd.DataFrame([
                        {"Pred ID": h.id, "Model": h.model_name, "Outcome": h.prediction_label, "Prob (%)": round(h.ckd_probability * 100, 1), "Risk": h.risk_tier}
                        for h in hist
                    ]),
                    use_container_width=True,
                    hide_index=True,
                )

    elif page == "ML Laboratory":
        st.markdown("## Machine Learning Laboratory & Model Comparison")
        c_opt1, c_opt2, c_opt3, c_opt4 = st.columns(4)
        folds = c_opt1.slider("CV Folds", 3, 10, 5)
        tune = c_opt2.checkbox("Hyperparameter Tuning", value=True)
        fs = c_opt3.checkbox("Feature Selection", value=True)
        cal = c_opt4.checkbox("Probability Calibration", value=True)
        if st.button("Run Training Pipeline", type="primary"):
            with st.spinner("Training models with stratified CV and calibration..."):
                new_b = train_and_evaluate_lab(st.session_state.dataset_df, cv_folds=folds, tune_hyperparams=tune, use_feature_selection=fs, calibrate_probabilities=cal)
                st.cache_resource.clear()
                bundle = new_b
            st.success(f"Trained version `{new_b['meta']['version_tag']}`.")
            st.rerun()

        meta = bundle["meta"]
        rows = []
        for mname, mvals in meta["models"].items():
            rows.append({
                "Model": mname,
                "Accuracy (%)": mvals["accuracy"],
                "Precision (%)": mvals["precision"],
                "Recall / Sensitivity (%)": mvals["sensitivity"],
                "Specificity (%)": mvals["specificity"],
                "F1 (%)": mvals["f1_score"],
                "ROC-AUC (%)": mvals["roc_auc"],
                "Brier Score": mvals["brier_score"],
            })
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

        fig_roc = go.Figure()
        for mname, mvals in meta["models"].items():
            rc = mvals["roc_curve"]
            fig_roc.add_trace(go.Scatter(x=rc["fpr"], y=rc["tpr"], mode="lines", name=f"{mname} ({mvals['roc_auc']}%)"))
        fig_roc.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Baseline", line=dict(dash="dash", color="gray")))
        fig_roc.update_layout(xaxis_title="False Positive Rate", yaxis_title="True Positive Rate", height=380)
        st.plotly_chart(fig_roc, use_container_width=True)

    elif page == "Explainability (XAI)":
        st.markdown("## Explainable AI (SHAP-Style & LIME Attributions)")
        df = st.session_state.dataset_df
        g_exp = compute_global_importance(df, bundle=bundle, sample_size=15)
        st.image(base64.b64decode(g_exp["summary_plot_b64"]), caption="Global Biomarker Importance", use_container_width=True)

        l_exp = explain_patient(DEFAULT_CLINICAL_ROW, bundle=bundle)
        st.caption(f"{l_exp['shap_note']} | {l_exp['lime_note']}")
        st.image(base64.b64decode(l_exp["waterfall_plot_b64"]), caption="Individual Case Feature Attribution", use_container_width=True)
        st.dataframe(pd.DataFrame(l_exp["lime_explanations"]), use_container_width=True, hide_index=True)

    elif page == "What-If Simulator":
        st.markdown("## Clinical What-If Risk Simulator")
        s1, s2, s3, s4 = st.columns(4)
        sc = s1.slider("Serum Creatinine (mg/dL)", 0.4, 15.0, 1.8, 0.1)
        hemo = s2.slider("Hemoglobin (g/dL)", 5.0, 18.0, 11.5, 0.1)
        bu = s3.slider("Blood Urea (mg/dL)", 10.0, 250.0, 55.0, 1.0)
        al = s4.slider("Albumin (0-5)", 0, 5, 2)
        sim_res = predict_patient({**DEFAULT_CLINICAL_ROW, "sc": sc, "hemo": hemo, "bu": bu, "al": al}, bundle=bundle)
        st.metric("Simulated CKD Probability", f"{sim_res['ckd_probability_pct']:.1f}% ({sim_res['risk_tier']})")

    elif page == "Analytics & Dataset":
        st.markdown("## Cohort Analytics & Dataset Explorer")
        df = st.session_state.dataset_df
        c1, c2 = st.columns(2)
        c1.plotly_chart(px.histogram(df, x="sc", color="classification", nbins=28, title="Serum Creatinine Distribution"), use_container_width=True)
        c2.plotly_chart(px.scatter(df, x="hemo", y="sc", color="classification", title="Hemoglobin vs. Serum Creatinine"), use_container_width=True)
        st.dataframe(df, use_container_width=True)

    elif page == "Reports Center":
        st.markdown("## Reports Center")
        preds = db.query(PredictionHistory).order_by(PredictionHistory.created_at.desc()).limit(20).all()
        if preds:
            chosen_pred_id = st.selectbox("Select Prediction Log", [p.id for p in preds])
            from backend.services.clinical_service import build_report_record
            if st.button("Generate & Save Report Record"):
                rep = build_report_record(db, chosen_pred_id, None, "pdf", f"Clinical-Report-{chosen_pred_id}")
                st.success(f"Saved report #{rep.id}: {rep.title}")

        reps = db.query(ReportRecord).order_by(ReportRecord.created_at.desc()).limit(15).all()
        if reps:
            st.dataframe(
                pd.DataFrame([{"Report ID": r.id, "Title": r.title, "Summary": r.summary_text} for r in reps]),
                use_container_width=True,
                hide_index=True,
            )
finally:
    db.close()
