from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from database.db import init_db
from backend.api.routes import router as clinical_router

init_db()

app = FastAPI(
    title="NephroAI – Kidney Disease Intelligence API",
    description="REST API for CKD prediction, SHAP/LIME explainability, patient records, simulation, analytics, and reports.",
    version="2.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(clinical_router)
