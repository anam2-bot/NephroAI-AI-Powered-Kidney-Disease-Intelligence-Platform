from typing import Optional
from fastapi import APIRouter, Depends, Header, HTTPException, Query
from sqlalchemy.orm import Session

from database.db import get_db, Patient, PredictionHistory, ReportRecord
from backend.schemas.contracts import (
    PatientCreateRequest,
    PredictionRequest,
    SimulationRequest,
    ReportCreateRequest,
)
from backend.services.clinical_service import (
    get_bundle,
    authorize_user,
    check_patient_access,
    create_patient_record,
    create_prediction_and_history,
    build_report_record,
)
from ml.explainability import explain_patient, compute_global_importance
from ml.pipeline import load_ckd_dataset, predict_patient

router = APIRouter(prefix="/api", tags=["NephroAI Clinical API"])


@router.get("/health")
def api_health():
    meta = get_bundle()["meta"]
    return {
        "status": "ok",
        "service": "NephroAI FastAPI Backend",
        "active_model": meta.get("best_model_name"),
        "version_tag": meta.get("version_tag"),
    }


@router.get("/models")
def api_models():
    meta = get_bundle()["meta"]
    return {
        "version_tag": meta.get("version_tag"),
        "best_model_name": meta.get("best_model_name"),
        "available_models": list(meta.get("models", {}).keys()),
        "feature_count": meta.get("feature_count"),
        "trained_at_utc": meta.get("trained_at_utc"),
    }


@router.get("/models/metrics")
def api_models_metrics():
    meta = get_bundle()["meta"]
    return {
        "version_tag": meta.get("version_tag"),
        "best_model_name": meta.get("best_model_name"),
        "models": meta.get("models", {}),
    }


@router.post("/predictions", status_code=201)
def api_create_prediction(req: PredictionRequest, db: Session = Depends(get_db)):
    data = req.model_dump(exclude={"patient_id", "patient_label", "model_name", "notes"})
    return create_prediction_and_history(
        db=db,
        payload_dict=data,
        patient_id=req.patient_id,
        model_name=req.model_name,
        notes=req.notes,
    )


@router.post("/predictions/explain")
def api_explain_prediction(req: PredictionRequest):
    data = req.model_dump(exclude={"patient_id", "patient_label", "model_name", "notes"})
    return explain_patient(data, model_name=req.model_name, bundle=get_bundle())


@router.get("/patients")
def api_list_patients(
    x_user: Optional[str] = Header(default="clinician"),
    x_password: Optional[str] = Header(default=None),
    db: Session = Depends(get_db),
):
    user = authorize_user(db, x_user, x_password)
    q = db.query(Patient)
    if user.role != "admin":
        q = q.filter((Patient.owner_id == user.id) | (Patient.owner_id.is_(None)))
    rows = q.order_by(Patient.id.desc()).all()
    return [
        {"id": p.id, "external_code": p.external_code, "full_name": p.full_name, "age": p.age, "sex": p.sex}
        for p in rows
    ]


@router.post("/patients", status_code=201)
def api_create_patient(
    req: PatientCreateRequest,
    x_user: Optional[str] = Header(default="clinician"),
    x_password: Optional[str] = Header(default=None),
    db: Session = Depends(get_db),
):
    authorize_user(db, x_user, x_password)
    p = create_patient_record(db, req.external_code, req.full_name, req.age, req.sex, req.owner_username or x_user)
    return {"id": p.id, "external_code": p.external_code, "full_name": p.full_name, "age": p.age, "sex": p.sex}


@router.get("/patients/{patient_id}")
def api_get_patient(
    patient_id: int,
    x_user: Optional[str] = Header(default="clinician"),
    x_password: Optional[str] = Header(default=None),
    db: Session = Depends(get_db),
):
    p = check_patient_access(db, patient_id, x_user, x_password)
    return {"id": p.id, "external_code": p.external_code, "full_name": p.full_name, "age": p.age, "sex": p.sex}


@router.get("/patients/{patient_id}/history")
def api_patient_history(
    patient_id: int,
    x_user: Optional[str] = Header(default="clinician"),
    x_password: Optional[str] = Header(default=None),
    db: Session = Depends(get_db),
):
    check_patient_access(db, patient_id, x_user, x_password)
    items = (
        db.query(PredictionHistory)
        .filter(PredictionHistory.patient_id == patient_id)
        .order_by(PredictionHistory.created_at.desc())
        .all()
    )
    return [
        {
            "id": h.id,
            "created_at": h.created_at.isoformat() if h.created_at else None,
            "model_name": h.model_name,
            "prediction_label": h.prediction_label,
            "ckd_probability": h.ckd_probability,
            "risk_tier": h.risk_tier,
        }
        for h in items
    ]


@router.post("/simulation")
def api_simulation(req: SimulationRequest):
    data = req.model_dump(exclude={"model_name"})
    return predict_patient(data, model_name=req.model_name, bundle=get_bundle())


@router.get("/analytics/overview")
def api_analytics_overview(db: Session = Depends(get_db)):
    df = load_ckd_dataset()
    meta = get_bundle()["meta"]
    global_xai = compute_global_importance(df, bundle=get_bundle(), sample_size=15)
    total_preds = db.query(PredictionHistory).count()
    total_patients = db.query(Patient).count()
    return {
        "dataset_rows": int(len(df)),
        "ckd_count": int((df["classification"] == "ckd").sum()),
        "non_ckd_count": int((df["classification"] == "notckd").sum()),
        "total_patients_db": total_patients,
        "total_predictions_db": total_preds,
        "best_model_name": meta.get("best_model_name"),
        "global_feature_importance": global_xai["global_importance"],
    }


@router.post("/reports", status_code=201)
def api_create_report(req: ReportCreateRequest, db: Session = Depends(get_db)):
    rep = build_report_record(db, req.prediction_id, req.patient_id, req.report_format, req.title)
    return {
        "id": rep.id,
        "prediction_id": rep.prediction_id,
        "patient_id": rep.patient_id,
        "title": rep.title,
        "summary": rep.summary_text,
    }


@router.get("/reports/{report_id}")
def api_get_report(report_id: int, db: Session = Depends(get_db)):
    rep = db.query(ReportRecord).filter(ReportRecord.id == report_id).first()
    if not rep:
        raise HTTPException(status_code=404, detail=f"Report {report_id} not found.")
    return {
        "id": rep.id,
        "prediction_id": rep.prediction_id,
        "patient_id": rep.patient_id,
        "report_format": rep.report_format,
        "title": rep.title,
        "summary": rep.summary_text,
        "created_at": rep.created_at.isoformat() if rep.created_at else None,
        "payload": rep.payload_json,
    }
