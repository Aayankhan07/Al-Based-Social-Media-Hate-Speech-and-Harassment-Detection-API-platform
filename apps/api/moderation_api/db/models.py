import datetime as dt
from datetime import datetime

from sqlalchemy import (
    JSON,
    Boolean,
    Date,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
    false,
    func,
    text,
    true,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from moderation_api.db.base import Base


def _ts():
    return mapped_column(DateTime(timezone=True), server_default=func.now())


class User(Base):
    __tablename__ = "users"
    id: Mapped[str] = mapped_column(String, primary_key=True)
    email: Mapped[str] = mapped_column(String, unique=True)
    role: Mapped[str] = mapped_column(String, default="developer")
    created_at: Mapped[datetime] = _ts()


class ApiKey(Base):
    __tablename__ = "api_keys"
    id: Mapped[str] = mapped_column(String, primary_key=True)
    user_id: Mapped[str] = mapped_column(ForeignKey("users.id"))
    name: Mapped[str] = mapped_column(String)
    environment: Mapped[str] = mapped_column(String)
    prefix: Mapped[str] = mapped_column(String, unique=True, index=True)
    key_hash: Mapped[str] = mapped_column(String)
    rate_limit_per_min: Mapped[int] = mapped_column(Integer, default=60)
    store_inputs: Mapped[bool] = mapped_column(Boolean, default=True)
    # Rules the key's owner sets in the console (spec 09, Per-key rules).
    strictness: Mapped[str] = mapped_column(String, default="medium", server_default="medium")
    block_words: Mapped[list] = mapped_column(JSON, default=list, server_default=text("'[]'"))
    allow_words: Mapped[list] = mapped_column(JSON, default=list, server_default=text("'[]'"))
    revoked_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = _ts()
    user: Mapped[User] = relationship()


class RequestRecord(Base):
    __tablename__ = "requests"
    id: Mapped[str] = mapped_column(String, primary_key=True)
    api_key_id: Mapped[str] = mapped_column(ForeignKey("api_keys.id"))
    endpoint: Mapped[str] = mapped_column(String)
    model_version: Mapped[str] = mapped_column(String, index=True)
    language_requested: Mapped[str] = mapped_column(String)
    language_detected: Mapped[str] = mapped_column(String)
    label: Mapped[str] = mapped_column(String)
    scores: Mapped[dict] = mapped_column(JSON)
    confidence: Mapped[float] = mapped_column(Float)
    target_groups: Mapped[list] = mapped_column(JSON)
    policy_category: Mapped[str] = mapped_column(String)
    severity: Mapped[str] = mapped_column(String)
    recommended_action: Mapped[str] = mapped_column(String)
    needs_review: Mapped[bool] = mapped_column(Boolean)
    explanation: Mapped[dict] = mapped_column(JSON)
    input_hash: Mapped[str] = mapped_column(String)
    # Images without a caption only: the picture hash, or "" when it could not be computed.
    image_phash: Mapped[str | None] = mapped_column(String, nullable=True)
    input_text: Mapped[str | None] = mapped_column(Text, nullable=True)
    input_blob_uri: Mapped[str | None] = mapped_column(String, nullable=True)
    context: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    latency_ms: Mapped[int] = mapped_column(Integer)
    created_at: Mapped[datetime] = _ts()
    api_key: Mapped[ApiKey] = relationship()

    __table_args__ = (
        Index("ix_requests_key_created", "api_key_id", "created_at"),
        Index("ix_requests_review_created", "needs_review", "created_at"),
    )


class Feedback(Base):
    __tablename__ = "feedback"
    id: Mapped[str] = mapped_column(String, primary_key=True)
    request_id: Mapped[str] = mapped_column(ForeignKey("requests.id"))
    api_key_id: Mapped[str] = mapped_column(ForeignKey("api_keys.id"))
    correct_label: Mapped[str] = mapped_column(String)
    correct_target_groups: Mapped[list | None] = mapped_column(JSON, nullable=True)
    note: Mapped[str | None] = mapped_column(String(500), nullable=True)
    created_at: Mapped[datetime] = _ts()


class ReviewItem(Base):
    __tablename__ = "review_items"
    id: Mapped[str] = mapped_column(String, primary_key=True)
    request_id: Mapped[str] = mapped_column(ForeignKey("requests.id"), unique=True)
    reason: Mapped[str] = mapped_column(String)
    status: Mapped[str] = mapped_column(String, default="pending")
    reviewer_id: Mapped[str | None] = mapped_column(ForeignKey("users.id"), nullable=True)
    final_label: Mapped[str | None] = mapped_column(String, nullable=True)
    final_target_groups: Mapped[list | None] = mapped_column(JSON, nullable=True)
    reviewer_note: Mapped[str | None] = mapped_column(Text, nullable=True)
    reviewed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    second_reviewer_id: Mapped[str | None] = mapped_column(String, nullable=True)
    second_label: Mapped[str | None] = mapped_column(String, nullable=True)
    # Phase 3: chosen for a blind second review when the first decision is made (spec 09).
    needs_second_review: Mapped[bool] = mapped_column(
        Boolean, default=False, server_default=false()
    )
    created_at: Mapped[datetime] = _ts()

    __table_args__ = (Index("ix_review_items_status_created", "status", "created_at"),)


class ImageMatch(Base):
    """A reviewer's decision on an image, reused for the same file (spec 09, Known images).
    Holds hashes only, never the image."""

    __tablename__ = "image_matches"
    id: Mapped[str] = mapped_column(String, primary_key=True)
    sha256: Mapped[str] = mapped_column(String, unique=True, index=True)
    phash: Mapped[str | None] = mapped_column(String, nullable=True)
    label: Mapped[str] = mapped_column(String)
    target_groups: Mapped[list] = mapped_column(JSON, default=list)
    request_id: Mapped[str] = mapped_column(String, index=True)
    created_at: Mapped[datetime] = _ts()


class ModelVersion(Base):
    __tablename__ = "model_versions"
    id: Mapped[str] = mapped_column(String, primary_key=True)
    detector: Mapped[str] = mapped_column(String)
    version: Mapped[str] = mapped_column(String, unique=True)
    artifact_uri: Mapped[str] = mapped_column(String)
    metrics: Mapped[dict] = mapped_column(JSON, default=dict)
    training_data_hash: Mapped[str] = mapped_column(String, default="")
    status: Mapped[str] = mapped_column(String, default="candidate")
    activated_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    retired_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = _ts()

    __table_args__ = (
        # Exactly one active version per detector (spec 03).
        Index(
            "uq_model_versions_one_active",
            "detector",
            unique=True,
            postgresql_where=text("status = 'active'"),
            sqlite_where=text("status = 'active'"),
        ),
    )


class ShadowPrediction(Base):
    __tablename__ = "shadow_predictions"
    id: Mapped[str] = mapped_column(String, primary_key=True)
    request_id: Mapped[str] = mapped_column(ForeignKey("requests.id"))
    model_version: Mapped[str] = mapped_column(String, index=True)
    label: Mapped[str] = mapped_column(String)
    scores: Mapped[dict] = mapped_column(JSON)
    latency_ms: Mapped[int] = mapped_column(Integer)
    created_at: Mapped[datetime] = _ts()


class AuditLog(Base):
    __tablename__ = "audit_log"
    id: Mapped[str] = mapped_column(String, primary_key=True)
    actor_id: Mapped[str] = mapped_column(String)
    action: Mapped[str] = mapped_column(String)
    subject: Mapped[str] = mapped_column(String, index=True)
    detail: Mapped[dict] = mapped_column(JSON, default=dict)
    created_at: Mapped[datetime] = _ts()


class UsageDaily(Base):
    """Per-key daily counts, materialised nightly from `requests` (spec 03)."""

    __tablename__ = "usage_daily"
    api_key_id: Mapped[str] = mapped_column(String, primary_key=True)
    date: Mapped[dt.date] = mapped_column(Date, primary_key=True)
    endpoint: Mapped[str] = mapped_column(String, primary_key=True)
    label: Mapped[str] = mapped_column(String, primary_key=True)
    count: Mapped[int] = mapped_column(Integer)
    created_at: Mapped[datetime] = _ts()


class RateLimitBucket(Base):
    """Token bucket per API key, shared by every replica (RATE_LIMIT_BACKEND=postgres)."""

    __tablename__ = "rate_limit_buckets"
    key_id: Mapped[str] = mapped_column(String, primary_key=True)
    tokens: Mapped[float] = mapped_column(Float)
    updated_s: Mapped[float] = mapped_column(Float)  # epoch seconds of the last refill
    # Whether the last request was let through; lets one statement decide and report.
    allowed: Mapped[bool] = mapped_column(Boolean, default=True, server_default=true())
    created_at: Mapped[datetime] = _ts()


class MetricsHistory(Base):
    """Time series of model metrics, e.g. weekly drift macro-F1 (spec 11)."""

    __tablename__ = "metrics_history"
    id: Mapped[str] = mapped_column(String, primary_key=True)
    detector: Mapped[str] = mapped_column(String)
    model_version: Mapped[str] = mapped_column(String)
    metric: Mapped[str] = mapped_column(String)
    value: Mapped[float] = mapped_column(Float)
    n: Mapped[int] = mapped_column(Integer)
    sample_date: Mapped[dt.date] = mapped_column(Date)
    detail: Mapped[dict] = mapped_column(JSON, default=dict)
    created_at: Mapped[datetime] = _ts()

    __table_args__ = (
        UniqueConstraint(
            "detector", "metric", "model_version", "sample_date", name="uq_metrics_history_sample"
        ),
    )
