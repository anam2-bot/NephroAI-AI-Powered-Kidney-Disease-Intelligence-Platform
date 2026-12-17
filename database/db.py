import os
import sqlite3
import hashlib
import secrets
import json
from datetime import datetime, timezone
from typing import Optional, Any, Dict, List

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_SQLITE_PATH = os.path.join(BASE_DIR, "nephroai_advanced.db")
DATABASE_URL = os.getenv("DATABASE_URL", f"sqlite:///{DEFAULT_SQLITE_PATH.replace(os.sep, '/')}")

try:
    from sqlalchemy import create_engine, Column, Integer, Float, String, DateTime, Text, JSON, ForeignKey
    from sqlalchemy.orm import declarative_base, sessionmaker, relationship
    HAS_SQLALCHEMY = True
except Exception:
    HAS_SQLALCHEMY = False


def hash_password(password: str, salt: Optional[str] = None) -> str:
    if not password or len(password) < 6:
        raise ValueError("Password must be at least 6 characters long.")
    if salt is None:
        salt = secrets.token_hex(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt.encode("utf-8"), 120_000).hex()
    return f"{salt}${digest}"


def verify_password(password: str, stored_hash: str) -> bool:
    if not stored_hash or "$" not in stored_hash:
        return False
    salt, expected = stored_hash.split("$", 1)
    actual = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt.encode("utf-8"), 120_000).hex()
    return secrets.compare_digest(actual, expected)


if HAS_SQLALCHEMY:
    connect_args = {"check_same_thread": False} if DATABASE_URL.startswith("sqlite") else {}
    engine = create_engine(DATABASE_URL, connect_args=connect_args, pool_pre_ping=True)
    SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    Base = declarative_base()

    class UserAccount(Base):
        __tablename__ = "user_accounts"
        id = Column(Integer, primary_key=True, index=True)
        username = Column(String(80), unique=True, index=True, nullable=False)
        role = Column(String(32), default="clinician", nullable=False)
        password_hash = Column(String(256), nullable=False)
        created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))

    class Patient(Base):
        __tablename__ = "patients"
        id = Column(Integer, primary_key=True, index=True)
        external_code = Column(String(64), unique=True, index=True, nullable=False)
        full_name = Column(String(120), nullable=False)
        age = Column(Float, nullable=True)
        sex = Column(String(24), default="unspecified")
        owner_id = Column(Integer, ForeignKey("user_accounts.id"), nullable=True, index=True)
        created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))

    class Assessment(Base):
        __tablename__ = "assessments"
        id = Column(Integer, primary_key=True, index=True)
        patient_id = Column(Integer, ForeignKey("patients.id"), nullable=False, index=True)
        recorded_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))
        clinical_features = Column(JSON, nullable=False)
        notes = Column(Text, default="")

    class PredictionHistory(Base):
        __tablename__ = "prediction_history"
        id = Column(Integer, primary_key=True, index=True)
        patient_id = Column(Integer, ForeignKey("patients.id"), nullable=True, index=True)
        assessment_id = Column(Integer, ForeignKey("assessments.id"), nullable=True, index=True)
        created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc), index=True)
        model_name = Column(String(120), nullable=False)
        model_version = Column(String(64), nullable=False)
        prediction_label = Column(String(64), nullable=False)
        ckd_probability = Column(Float, nullable=False)
        risk_tier = Column(String(32), nullable=False)
        latency_ms = Column(Float, default=0.0)
        input_snapshot = Column(JSON, nullable=False)
        explanation_snapshot = Column(JSON, nullable=True)

    class ModelMetadata(Base):
        __tablename__ = "model_metadata"
        id = Column(Integer, primary_key=True, index=True)
        version_tag = Column(String(64), unique=True, index=True, nullable=False)
        best_model_name = Column(String(120), nullable=False)
        dataset_name = Column(String(128), default="kidney_disease.csv")
        dataset_rows = Column(Integer, nullable=False)
        feature_count = Column(Integer, nullable=False)
        metrics_json = Column(JSON, nullable=False)
        created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))

    class ReportRecord(Base):
        __tablename__ = "report_records"
        id = Column(Integer, primary_key=True, index=True)
        patient_id = Column(Integer, ForeignKey("patients.id"), nullable=True, index=True)
        prediction_id = Column(Integer, ForeignKey("prediction_history.id"), nullable=True, index=True)
        report_format = Column(String(16), default="pdf")
        title = Column(String(180), nullable=False)
        summary_text = Column(Text, default="")
        payload_json = Column(JSON, nullable=False)
        created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))

    def init_db():
        Base.metadata.create_all(bind=engine)

    def get_db():
        db = SessionLocal()
        try:
            yield db
        finally:
            db.close()

else:
    def _sqlite_path() -> str:
        if DATABASE_URL.startswith("sqlite:///"):
            return DATABASE_URL.replace("sqlite:///", "", 1)
        return DEFAULT_SQLITE_PATH

    class _Record:
        def __init__(self, **kwargs):
            for k, v in kwargs.items():
                setattr(self, k, v)

    class UserAccount(_Record):
        pass

    class Patient(_Record):
        pass

    class Assessment(_Record):
        pass

    class PredictionHistory(_Record):
        pass

    class ModelMetadata(_Record):
        pass

    class ReportRecord(_Record):
        pass

    class _Query:
        def __init__(self, session, model_cls):
            self.session = session
            self.model_cls = model_cls
            self._filters = []
            self._order_desc = False
            self._limit = None

        def filter(self, *args):
            self._filters.extend(args)
            return self

        def order_by(self, *args):
            self._order_desc = True
            return self

        def limit(self, n: int):
            self._limit = n
            return self

        def _rows(self) -> List[Dict[str, Any]]:
            cur = self.session.conn.cursor()
            table_map = {
                UserAccount: "user_accounts",
                Patient: "patients",
                Assessment: "assessments",
                PredictionHistory: "prediction_history",
                ModelMetadata: "model_metadata",
                ReportRecord: "report_records",
            }
            t = table_map[self.model_cls]
            sql = f"SELECT * FROM {t}"
            params = []
            if self._filters:
                clauses = []
                for f in self._filters:
                    if callable(f):
                        clauses.append("1=1")
                    elif isinstance(f, tuple) and len(f) == 2:
                        clauses.append(f"{f[0]} = ?")
                        params.append(f[1])
                if clauses:
                    sql += " WHERE " + " AND ".join(clauses)
            sql += " ORDER BY id DESC" if self._order_desc else " ORDER BY id ASC"
            if self._limit is not None:
                sql += f" LIMIT {int(self._limit)}"
            cur.execute(sql, params)
            cols = [d[0] for d in cur.description]
            return [dict(zip(cols, r)) for r in cur.fetchall()]

        def all(self):
            return [self._hydrate(r) for r in self._rows()]

        def first(self):
            rows = self._rows()
            return self._hydrate(rows[0]) if rows else None

        def count(self) -> int:
            return len(self._rows())

        def _hydrate(self, d: Dict[str, Any]):
            if self.model_cls is PredictionHistory:
                for jk in ("input_snapshot", "explanation_snapshot"):
                    if isinstance(d.get(jk), str):
                        try:
                            d[jk] = json.loads(d[jk])
                        except Exception:
                            pass
            elif self.model_cls is ReportRecord and isinstance(d.get("payload_json"), str):
                try:
                    d["payload_json"] = json.loads(d["payload_json"])
                except Exception:
                    pass
            return self.model_cls(**d)

    class SessionLocal:
        def __init__(self):
            self.conn = sqlite3.connect(_sqlite_path(), check_same_thread=False)
            self._pending_add = []
            self._pending_delete = []

        def query(self, model_cls):
            return _Query(self, model_cls)

        def add(self, obj):
            self._pending_add.append(obj)

        def delete(self, obj):
            self._pending_delete.append(obj)

        def flush(self):
            self.commit()

        def commit(self):
            cur = self.conn.cursor()
            now_s = datetime.now(timezone.utc).isoformat()
            for obj in self._pending_add:
                if isinstance(obj, Patient):
                    cur.execute(
                        "INSERT INTO patients (external_code, full_name, age, sex, owner_id, created_at) VALUES (?, ?, ?, ?, ?, ?)",
                        (getattr(obj, "external_code", ""), getattr(obj, "full_name", ""), getattr(obj, "age", None), getattr(obj, "sex", "unspecified"), getattr(obj, "owner_id", None), now_s),
                    )
                    obj.id = cur.lastrowid
                elif isinstance(obj, UserAccount):
                    cur.execute(
                        "INSERT INTO user_accounts (username, role, password_hash, created_at) VALUES (?, ?, ?, ?)",
                        (obj.username, obj.role, obj.password_hash, now_s),
                    )
                    obj.id = cur.lastrowid
                elif isinstance(obj, PredictionHistory):
                    cur.execute(
                        "INSERT INTO prediction_history (patient_id, assessment_id, created_at, model_name, model_version, prediction_label, ckd_probability, risk_tier, latency_ms, input_snapshot, explanation_snapshot) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                        (
                            getattr(obj, "patient_id", None),
                            getattr(obj, "assessment_id", None),
                            now_s,
                            obj.model_name,
                            obj.model_version,
                            obj.prediction_label,
                            obj.ckd_probability,
                            obj.risk_tier,
                            getattr(obj, "latency_ms", 0.0),
                            json.dumps(getattr(obj, "input_snapshot", {})),
                            json.dumps(getattr(obj, "explanation_snapshot", [])),
                        ),
                    )
                    obj.id = cur.lastrowid
                elif isinstance(obj, ReportRecord):
                    cur.execute(
                        "INSERT INTO report_records (patient_id, prediction_id, report_format, title, summary_text, payload_json, created_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
                        (
                            getattr(obj, "patient_id", None),
                            getattr(obj, "prediction_id", None),
                            getattr(obj, "report_format", "pdf"),
                            obj.title,
                            getattr(obj, "summary_text", ""),
                            json.dumps(getattr(obj, "payload_json", {})),
                            now_s,
                        ),
                    )
                    obj.id = cur.lastrowid
            for obj in self._pending_delete:
                if isinstance(obj, Patient) and getattr(obj, "id", None) is not None:
                    cur.execute("DELETE FROM patients WHERE id = ?", (obj.id,))
            self.conn.commit()
            self._pending_add.clear()
            self._pending_delete.clear()

        def refresh(self, obj):
            pass

        def close(self):
            self.conn.close()

    def init_db():
        conn = sqlite3.connect(_sqlite_path(), check_same_thread=False)
        cur = conn.cursor()
        cur.executescript("""
            CREATE TABLE IF NOT EXISTS user_accounts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT UNIQUE NOT NULL,
                role TEXT NOT NULL DEFAULT 'clinician',
                password_hash TEXT NOT NULL,
                created_at TEXT
            );
            CREATE TABLE IF NOT EXISTS patients (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                external_code TEXT UNIQUE NOT NULL,
                full_name TEXT NOT NULL,
                age REAL,
                sex TEXT DEFAULT 'unspecified',
                owner_id INTEGER,
                created_at TEXT
            );
            CREATE TABLE IF NOT EXISTS assessments (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                patient_id INTEGER NOT NULL,
                recorded_at TEXT,
                clinical_features TEXT NOT NULL,
                notes TEXT DEFAULT ''
            );
            CREATE TABLE IF NOT EXISTS prediction_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                patient_id INTEGER,
                assessment_id INTEGER,
                created_at TEXT,
                model_name TEXT NOT NULL,
                model_version TEXT NOT NULL,
                prediction_label TEXT NOT NULL,
                ckd_probability REAL NOT NULL,
                risk_tier TEXT NOT NULL,
                latency_ms REAL DEFAULT 0.0,
                input_snapshot TEXT NOT NULL,
                explanation_snapshot TEXT
            );
            CREATE TABLE IF NOT EXISTS model_metadata (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                version_tag TEXT UNIQUE NOT NULL,
                best_model_name TEXT NOT NULL,
                dataset_name TEXT DEFAULT 'kidney_disease.csv',
                dataset_rows INTEGER NOT NULL,
                feature_count INTEGER NOT NULL,
                metrics_json TEXT NOT NULL,
                created_at TEXT
            );
            CREATE TABLE IF NOT EXISTS report_records (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                patient_id INTEGER,
                prediction_id INTEGER,
                report_format TEXT DEFAULT 'pdf',
                title TEXT NOT NULL,
                summary_text TEXT DEFAULT '',
                payload_json TEXT NOT NULL,
                created_at TEXT
            );
        """)
        conn.commit()
        conn.close()
