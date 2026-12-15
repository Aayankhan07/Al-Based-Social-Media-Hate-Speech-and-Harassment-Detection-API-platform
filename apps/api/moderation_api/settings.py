import re
from functools import lru_cache

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    env: str = "dev"
    log_level: str = "INFO"
    git_sha: str = "dev"
    database_url: str = "postgresql+psycopg://postgres:postgres@localhost:5432/moderation"

    text_detector: str = "stub"
    text_model_path: str = "./artifacts/text"
    text_model_file: str = "model.onnx"
    # "deferred": flagged texts get explanation.method="pending" and spans arrive via
    # GET /v1/requests/{id}/explanation; "sync": spans are computed inside the request.
    text_explanations: str = "deferred"
    # Phase 3: a second text model scored on every live text request (spec 09, shadow).
    shadow_text_detector: str = "none"  # none | stub | onnx
    shadow_text_model_path: str = "./artifacts/text-shadow"
    image_detector: str = "none"
    image_model_path: str = "./artifacts/image"
    image_detector_url: str = ""
    thread_detector: str = "none"
    langid_detector: str = "heuristic"
    langid_model_path: str = "./artifacts/langid"
    require_detectors: str = "text"
    detector_timeout_s: float = 5.0
    image_detector_timeout_s: float = 15.0
    # Bearer token between the API and a remote detector (detector_server); empty = no auth.
    detector_shared_token: str = ""
    image_device: str = "cpu"  # "cpu" or "cuda" for IMAGE_DETECTOR=clip
    thread_detector_timeout_s: float = 15.0
    onnx_threads: int = 2

    rate_limit_default_per_min: int = 60
    rate_limit_backend: str = "memory"
    # Global per-client-address limit on /v1/* in front of auth (spec 13); 0 disables.
    ip_rate_limit_per_min: int = Field(200, ge=0)
    # Proxies in front of the API that append to X-Forwarded-For. 0: ignore the header.
    # uvicorn's own proxy handling (FORWARDED_ALLOW_IPS, default 127.0.0.1) runs first: never set
    # it to * (docs/deploy.md).
    ip_rate_limit_trusted_proxy_hops: int = Field(0, ge=0)
    # Longest a Postgres rate-limit check may take before the request gets 503.
    rate_limit_timeout_s: float = 5.0
    max_text_chars: int = 10000
    max_image_bytes: int = 5 * 1024 * 1024
    max_thread_messages: int = 200
    review_sample_rate: float = 0.01
    enforce_active_version: bool = False
    input_retention_days: int = 30
    cors_origins: str = "http://localhost:3000"
    # Valid API keys are remembered this long per process (0 disables); revoking a key
    # through the API clears it at once.
    api_key_cache_seconds: int = 30
    db_pool_size: int = 20
    db_max_overflow: int = 30
    supabase_url: str = ""
    supabase_jwt_secret: str = ""

    @field_validator("image_device")
    @classmethod
    def _device(cls, v: str) -> str:
        v = v.strip().lower()
        if not re.fullmatch(r"cpu|cuda(:\d+)?", v):
            raise ValueError("IMAGE_DEVICE must be cpu, cuda or cuda:<n>")
        return v

    @field_validator("database_url")
    @classmethod
    def _psycopg_driver(cls, v: str) -> str:
        # DECISION: hosted Postgres (Supabase) hands out postgresql:// URLs; SQLAlchemy
        # would pick psycopg2, which is not installed. Use psycopg (v3) unless a driver is set.
        for plain in ("postgresql://", "postgres://"):
            if v.startswith(plain):
                return "postgresql+psycopg://" + v[len(plain) :]
        return v


@lru_cache
def get_settings() -> Settings:
    return Settings()
