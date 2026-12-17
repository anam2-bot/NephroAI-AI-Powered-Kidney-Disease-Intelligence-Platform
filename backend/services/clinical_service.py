from typing import Optional
from fastapi import HTTPException
from sqlalchemy.orm import Session

from database.db import (
    Patient,
    Assessment,
    PredictionHistory,
    ModelMetadata,
    ReportRecord,
    UserAccount,
    verify_password,
)
from ml.pipeline import load_or_train_bundle, predict_patient, load_ckd_dataset
from ml.explainability import explain_patient, compute_global_importance
from reporting.exporter import generate_prediction_pdf, export_prediction_json, export_prediction_csv

BUNDLE = load_or_train_bundle()


def get_bundle():
    return BUNDLE


def authorize_user(db: Session, username: Optional[str], password: Optional[str]) -> UserAccount:
    if not username:
        raise HTTPException(status_code=401, detail="Authentication required: missing username.")
    user = db.query(UserAccount).filter(UserAccount.username == username).first()
    if not user:
        raise HTTPException(status_code=401, detail="Invalid credentials: user not found.")
    if password is not None and not verify_password(password, user.password_hash):
        raise HTTPException(status_code=401, detail="Invalid credentials: password mismatch.")
    return user


def check_patient_access(db: Session, patient_id: int, username: Optional[str], password: Optional[str] = None) -> Patient:
    user = authorize_user(db, username, password)
    patient = db.query(Patient).filter(Patient.id == patient_id).first()
    if not patient:
        raise HTTPException(status_code=404, detail=f"Patient {patient_id} not found.")
    if user.role != "admin" and patient.owner_id is not None and patient.owner_id != user.id:
        raise HTTPException(status_code=403, detail="Forbidden: user is not authorized for this patient record.")
    return patient


def create_patient_record(db: Session, external_code: str, full_name: str, age: Optional[float], sex: str, owner_username: Optional[str]):
    existing = db.query(Patient).filter(Patient.external_code == external_code).first()
    if existing:
        raise HTTPException(status_code=409, detail=f"Patient external_code '{external_code}' already exists.")
    owner = db.query(UserAccount).filter(UserAccount.username == (owner_username or "clinician")).first()
    p = Patient(
        external_code=external_code,
        full_name=full_name,
        age=age,
        sex=sex,
        owner_id=owner.id if owner else None,
    )
    db.add(p)
    db.commit()
    db.refresh(p)
    return p


def create_prediction_and_history(db: Session, payload_dict: dict, patient_id: Optional[int], model_name: Optional[str], notes: str = ""):
    linked_patient = None
    if patient_id is not None:
        linked_patient = db.query(Patient).filter(Patient.id == patient_id).first()
        if not linked_patient:
            raise HTTPException(status_code=404, detail=f"Patient {patient_id} not found.")

    res = predict_patient(payload_dict, model_name=model_name, bundle=BUNDLE)
    exp = explain_patient(payload_dict, model_name=res["model_name"], bundle=BUNDLE)

    assessment = None
    if linked_patient is not None:
        assessment = Assessment(
            patient_id=linked_patient.id,
            clinical_features=res["normalized_inputs"],
            notes=notes,
        )
        db.add(assessment)
        db.flush()

    hist = PredictionHistory(
        patient_id=linked_patient.id if linked_patient else None,
        assessment_id=assessment.id if assessment else None,
        model_name=res["model_name"],
        model_version=res["model_version"],
        prediction_label=res["prediction_label"],
        ckd_probability=res["ckd_probability"],
        risk_tier=res["risk_tier"],
        latency_ms=res["latency_ms"],
        input_snapshot=res["normalized_inputs"],
        explanation_snapshot=exp["attributions"][:8],
    )
    db.add(hist)
    db.commit()
    db.refresh(hist)

    return {
        "prediction_id": hist.id,
        "patient_id": hist.patient_id,
        "assessment_id": hist.assessment_id,
        **res,
        "top_drivers": exp["attributions"][:8],
    }


def build_report_record(db: Session, prediction_id: int, patient_id: Optional[int], report_format: str = "pdf", title: Optional[str] = None):
    pred = db.query(PredictionHistory).filter(PredictionHistory.id == prediction_id).first()
    if not pred:
        raise HTTPException(status_code=404, detail=f"Prediction {prediction_id} not found.")

    pid = patient_id if patient_id is not None else pred.patient_id
    result_dict = {
        "model_name": pred.model_name,
        "model_version": pred.model_version,
        "prediction_label": pred.prediction_label,
        "ckd_probability": pred.ckd_probability,
        "ckd_probability_pct": round(pred.ckd_probability * 100, 2),
        "risk_tier": pred.risk_tier,
        "latency_ms": pred.latency_ms,
        "normalized_inputs": pred.input_snapshot,
        "top_drivers": pred.explanation_snapshot or [],
    }
    label = title or f"Report-Pred-{pred.id}"
    pdf_b64 = base64.b64encode(generate_prediction_pdf(result_dict, patient_label=label)).decode("utf-8")
    json_str = export_prediction_json(result_dict, patient_label=label)
    csv_str = export_prediction_csv(result_dict, patient_label=label).decode("utf-8")

    rep = ReportRecord(
        patient_id=pid,
        prediction_id=pred.id,
        report_format=report_format,
        title=label,
        summary_text=f"{pred.prediction_label} ({pred.ckd_probability*100:.1f}% risk, {pred.risk_tier})",
        payload_json={
            "result": result_dict,
            "pdf_base64": pdf_b64,
            "json_export": json_str,
            "csv_export": csv_str,
        },
    )
    db.add(rep)
    db.commit()
    db.refresh(rep)
    return rep
