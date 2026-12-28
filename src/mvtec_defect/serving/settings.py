"""Service settings, read from environment variables such as DEFECT_MODELS_DIR."""

from __future__ import annotations

from pathlib import Path

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Settings with their defaults."""

    model_config = SettingsConfigDict(env_prefix="DEFECT_", env_ignore_empty=True)

    models_dir: Path = Path("models")
    api_key: SecretStr | None = Field(default=None, min_length=16)
    max_upload_bytes: int = Field(default=10 * 1024 * 1024, gt=0)
    threads_per_request: int = Field(default=4, gt=0)
    max_parallel_requests: int = Field(default=2, gt=0)
    queue_timeout_seconds: float = Field(default=5.0, ge=0)
    drift_window: int = Field(default=50, ge=20)
