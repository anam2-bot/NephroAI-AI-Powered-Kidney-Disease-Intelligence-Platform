from typing import Optional, Dict, Any, List
from pydantic import BaseModel, Field, field_validator


class AuthUserCreate(BaseModel):
    username: str = Field(..., min_length=3, max_length=80)
    password: str = Field(..., min_length=6, max_length=128)
    role: str = Field(default="clinician")


class PatientCreateRequest(BaseModel):
    external_code: str = Field(..., min_length=2, max_length=64)
    full_name: str = Field(..., min_length=2, max_length=120)
    age: Optional[float] = Field(default=None, ge=1, le=120)
    sex: str = Field(default="unspecified", max_length=24)
    owner_username: Optional[str] = Field(default="clinician")


class ClinicalBiomarkerPayload(BaseModel):
    age: float = Field(default=54.0, ge=1, le=120)
    bp: float = Field(default=80.0, ge=40, le=240)
    sg: float = Field(default=1.015, ge=1.000, le=1.035)
    al: int = Field(default=1, ge=0, le=5)
    su: int = Field(default=0, ge=0, le=5)
    rbc: str = Field(default="normal")
    pc: str = Field(default="normal")
    pcc: str = Field(default="notpresent")
    ba: str = Field(default="notpresent")
    bgr: float = Field(default=135.0, ge=20, le=600)
    bu: float = Field(default=48.0, ge=1, le=450)
    sc: float = Field(default=1.6, ge=0.1, le=35.0)
    sod: float = Field(default=137.0, ge=90, le=185)
    pot: float = Field(default=4.6, ge=1.5, le=12.0)
    hemo: float = Field(default=12.2, ge=2.0, le=25.0)
    pcv: float = Field(default=37.0, ge=10, le=65)
    wc: float = Field(default=8200.0, ge=1000, le=40000)
    rc: float = Field(default=4.4, ge=1.5, le=8.5)
    htn: str = Field(default="yes")
    dm: str = Field(default="no")
    cad: str = Field(default="no")
    appet: str = Field(default="good")
    pe: str = Field(default="no")
    ane: str = Field(default="no")

    @field_validator("htn", "dm", "cad", "pe", "ane")
    @classmethod
    def norm_yes_no(cls, v: str) -> str:
        s = str(v).strip().lower()
        if s in ("yes", "y", "1", "true"):
            return "yes"
        if s in ("no", "n", "0", "false"):
            return "no"
        raise ValueError("Must be 'yes' or 'no'")


class PredictionRequest(ClinicalBiomarkerPayload):
    patient_id: Optional[int] = Field(default=None)
    patient_label: str = Field(default="Clinical Case", max_length=120)
    model_name: Optional[str] = Field(default=None)
    notes: str = Field(default="")


class SimulationRequest(ClinicalBiomarkerPayload):
    model_name: Optional[str] = Field(default=None)


class ReportCreateRequest(BaseModel):
    prediction_id: int
    patient_id: Optional[int] = None
    report_format: str = Field(default="pdf")
    title: Optional[str] = None
