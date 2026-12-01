"""SQLAlchemy models (9 tables) and DB session helpers."""
from contextlib import contextmanager
from datetime import datetime
from typing import Optional

from sqlalchemy import (Boolean, DateTime, Float, ForeignKey, Integer, String, Text,
                        create_engine)
from sqlalchemy.orm import (DeclarativeBase, Mapped, mapped_column, relationship,
                            sessionmaker)

import config


class Base(DeclarativeBase):
    pass


def _now():
    return datetime.utcnow()


class Department(Base):
    __tablename__ = "departments"
    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(String(100), unique=True)
    description: Mapped[Optional[str]] = mapped_column(String(255))
    users = relationship("User", back_populates="department")
    complaints = relationship("Complaint", back_populates="department")


class User(Base):
    __tablename__ = "users"
    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(String(80))
    email: Mapped[str] = mapped_column(String(120), unique=True, index=True)
    password_hash: Mapped[str] = mapped_column(String(255))
    role: Mapped[str] = mapped_column(String(20))  # citizen | officer | admin
    department_id: Mapped[Optional[int]] = mapped_column(ForeignKey("departments.id"))
    active: Mapped[bool] = mapped_column(Boolean, default=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_now)
    department = relationship("Department", back_populates="users")
    complaints = relationship("Complaint", back_populates="citizen",
                              foreign_keys="Complaint.user_id")


class Complaint(Base):
    __tablename__ = "complaints"
    id: Mapped[int] = mapped_column(primary_key=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id"))
    department_id: Mapped[int] = mapped_column(ForeignKey("departments.id"))
    assigned_officer_id: Mapped[Optional[int]] = mapped_column(ForeignKey("users.id"))
    title: Mapped[str] = mapped_column(String(120))
    description: Mapped[str] = mapped_column(Text)
    location: Mapped[str] = mapped_column(String(100), index=True)
    category: Mapped[str] = mapped_column(String(40))          # AI predicted
    category_confidence: Mapped[float] = mapped_column(Float, default=0.0)
    status: Mapped[str] = mapped_column(String(20), default="Submitted")
    priority: Mapped[str] = mapped_column(String(10), default="Low")
    urgency: Mapped[str] = mapped_column(String(10), default="Low")
    sentiment: Mapped[str] = mapped_column(String(10), default="Neutral")
    frustration: Mapped[bool] = mapped_column(Boolean, default=False)
    safety_flag: Mapped[bool] = mapped_column(Boolean, default=False)
    image_path: Mapped[Optional[str]] = mapped_column(String(255))
    resolution_notes: Mapped[Optional[str]] = mapped_column(Text)
    investigation_findings: Mapped[Optional[str]] = mapped_column(Text)
    # Duplicate workflow: None | Related | Suggested | Confirmed | Rejected (never auto-merged)
    duplicate_of_id: Mapped[Optional[int]] = mapped_column(ForeignKey("complaints.id"))
    duplicate_score: Mapped[Optional[float]] = mapped_column(Float)
    duplicate_status: Mapped[str] = mapped_column(String(15), default="None")
    recurred: Mapped[Optional[bool]] = mapped_column(Boolean)  # recurrence outcome label
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_now, index=True)
    resolved_at: Mapped[Optional[datetime]] = mapped_column(DateTime)

    citizen = relationship("User", foreign_keys=[user_id], back_populates="complaints")
    officer = relationship("User", foreign_keys=[assigned_officer_id])
    department = relationship("Department", back_populates="complaints")
    history = relationship("ComplaintHistory", back_populates="complaint",
                           cascade="all, delete-orphan", order_by="ComplaintHistory.id")
    embedding = relationship("ComplaintEmbedding", back_populates="complaint",
                             uselist=False, cascade="all, delete-orphan")


class ComplaintHistory(Base):
    __tablename__ = "complaint_history"
    id: Mapped[int] = mapped_column(primary_key=True)
    complaint_id: Mapped[int] = mapped_column(ForeignKey("complaints.id"))
    old_status: Mapped[Optional[str]] = mapped_column(String(20))
    new_status: Mapped[str] = mapped_column(String(20))
    note: Mapped[Optional[str]] = mapped_column(Text)
    changed_by: Mapped[Optional[int]] = mapped_column(ForeignKey("users.id"))
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_now)
    complaint = relationship("Complaint", back_populates="history")


class ComplaintEmbedding(Base):
    __tablename__ = "complaint_embeddings"
    complaint_id: Mapped[int] = mapped_column(ForeignKey("complaints.id"), primary_key=True)
    vector: Mapped[str] = mapped_column(Text)  # JSON list of floats
    model_name: Mapped[str] = mapped_column(String(80))
    complaint = relationship("Complaint", back_populates="embedding")


class RootCauseReport(Base):
    __tablename__ = "root_cause_reports"
    id: Mapped[int] = mapped_column(primary_key=True)
    department_id: Mapped[Optional[int]] = mapped_column(ForeignKey("departments.id"))
    location: Mapped[Optional[str]] = mapped_column(String(100))
    complaint_ids: Mapped[str] = mapped_column(Text)   # JSON list
    report_json: Mapped[str] = mapped_column(Text)     # validated structured report
    status: Mapped[str] = mapped_column(String(20), default="Pending Review")
    reviewed_by: Mapped[Optional[int]] = mapped_column(ForeignKey("users.id"))
    review_note: Mapped[Optional[str]] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_now)


class Recommendation(Base):
    __tablename__ = "recommendations"
    id: Mapped[int] = mapped_column(primary_key=True)
    department_id: Mapped[Optional[int]] = mapped_column(ForeignKey("departments.id"))
    location: Mapped[Optional[str]] = mapped_column(String(100))
    category: Mapped[Optional[str]] = mapped_column(String(40))
    action: Mapped[str] = mapped_column(Text)
    source: Mapped[str] = mapped_column(String(80))
    report_id: Mapped[Optional[int]] = mapped_column(ForeignKey("root_cause_reports.id"))
    status: Mapped[str] = mapped_column(String(20), default="Proposed")  # Proposed/Accepted/Rejected/Completed
    assigned_to: Mapped[Optional[int]] = mapped_column(ForeignKey("users.id"))
    note: Mapped[Optional[str]] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_now)
    updated_at: Mapped[datetime] = mapped_column(DateTime, default=_now, onupdate=_now)


class ModelPrediction(Base):
    __tablename__ = "model_predictions"
    id: Mapped[int] = mapped_column(primary_key=True)
    department_id: Mapped[int] = mapped_column(ForeignKey("departments.id"))
    location: Mapped[str] = mapped_column(String(100))
    risk_score: Mapped[float] = mapped_column(Float)
    risk_level: Mapped[str] = mapped_column(String(10))
    rf_estimate: Mapped[Optional[float]] = mapped_column(Float)
    factors: Mapped[str] = mapped_column(Text)  # JSON
    model_type: Mapped[str] = mapped_column(String(40))
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_now)


class AuditLog(Base):
    __tablename__ = "audit_logs"
    id: Mapped[int] = mapped_column(primary_key=True)
    user_id: Mapped[Optional[int]] = mapped_column(ForeignKey("users.id"))
    action: Mapped[str] = mapped_column(String(60))
    details: Mapped[Optional[str]] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_now)


_args = {"check_same_thread": False} if config.DATABASE_URL.startswith("sqlite") else {}
engine = create_engine(config.DATABASE_URL, connect_args=_args)
SessionLocal = sessionmaker(bind=engine, expire_on_commit=False)


@contextmanager
def session_scope():
    s = SessionLocal()
    try:
        yield s
        s.commit()
    except Exception:
        s.rollback()
        raise
    except BaseException:      # Streamlit's st.rerun()/st.stop() are control-flow signals: keep the work
        s.commit()
        raise
    finally:
        s.close()


def init_db():
    Base.metadata.create_all(engine)