import os
import importlib
import joblib
import pandas as pd

from ml.pipeline import load_ckd_dataset, ensure_v5_artifacts_present, train_and_evaluate_lab, predict_patient, DEFAULT_CLINICAL_ROW
from ml.explainability import explain_patient, compute_global_importance
from reporting.exporter import generate_prediction_pdf, export_prediction_json, export_prediction_csv
from database.db import init_db, SessionLocal, Patient, hash_password, verify_password


def test_imports_and_3d_component():
    for mod in ["ml.pipeline", "ml.explainability", "database.db", "reporting.exporter", "components.kidney_3d", "styles.theme"]:
        importlib.import_module(mod)
    from components.kidney_3d import render_3d_kidney_lab
    assert callable(render_3d_kidney_lab)


def test_v5_artifacts_and_ml_pipeline():
    df = load_ckd_dataset()
    assert len(df) == 400
    best_v5, all_v5 = ensure_v5_artifacts_present(df)
    assert best_v5 is not None and len(all_v5) >= 3

    bundle = train_and_evaluate_lab(df=df, cv_folds=3, tune_hyperparams=False, calibrate_probabilities=True)
    assert len(bundle["models"]) == 4
    best_name = bundle["meta"]["best_model_name"]
    m = bundle["meta"]["models"][best_name]
    for k in ["accuracy", "precision", "recall", "f1_score", "roc_auc", "sensitivity", "specificity", "brier_score"]:
        assert k in m

    pred = predict_patient({**DEFAULT_CLINICAL_ROW, "sc": 4.5, "hemo": 9.0, "al": 4, "htn": "yes"}, bundle=bundle)
    assert pred["prediction_class"] == 1
    assert pred["ckd_probability"] > 0.6


def test_xai_and_reports():
    bundle = train_and_evaluate_lab(cv_folds=3, tune_hyperparams=False)
    df = load_ckd_dataset()
    local_exp = explain_patient(DEFAULT_CLINICAL_ROW, bundle=bundle)
    assert len(local_exp["attributions"]) > 0
    assert len(local_exp["lime_explanations"]) > 0
    assert len(local_exp["waterfall_plot_b64"]) > 100

    glob_exp = compute_global_importance(df, bundle=bundle, sample_size=10)
    assert len(glob_exp["global_importance"]) > 0
    assert len(glob_exp["summary_plot_b64"]) > 100

    pdf = generate_prediction_pdf(local_exp, patient_label="AUDIT-PT-01")
    assert pdf.startswith(b"%PDF")
    assert "AUDIT-PT-01" in export_prediction_json(local_exp, "AUDIT-PT-01")
    assert b"AUDIT-PT-01" in export_prediction_csv(local_exp, "AUDIT-PT-01")


def test_database_and_password_hashing():
    init_db()
    pw_hash = hash_password("SecurePass123!")
    assert verify_password("SecurePass123!", pw_hash)
    assert not verify_password("WrongPass!", pw_hash)

    db = SessionLocal()
    try:
        code = f"PT-TEST-{os.getpid()}"
        p = Patient(external_code=code, full_name="Test Patient", age=48.0, sex="female")
        db.add(p)
        db.commit()
        db.refresh(p)
        fetched = db.query(Patient).filter(Patient.id == p.id).first()
        assert fetched is not None and fetched.external_code == code
        db.delete(fetched)
        db.commit()
    finally:
        db.close()
