"""Settings, read from the environment and checked once at start."""

import os
import sys
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, ValidationError, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

REPOSITORY_ROOT = Path(__file__).resolve().parents[3]


def default_data_folder() -> Path:
    """Keep documents and engines out of the repository and out of synced folders."""
    if sys.platform == "win32":
        return Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData/Local")) / "foliotext"
    return Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local/share")) / "foliotext"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="FOLIOTEXT_",
        # Container setups pass every setting, and leave the unused ones empty.
        env_ignore_empty=True,
        env_file=(REPOSITORY_ROOT / ".env", ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    mode: Literal["private", "public"] = "private"
    database_url: str = Field(
        description="PostgreSQL address, postgresql://user:password@host/name"
    )
    public_url: str = Field(
        default="http://localhost:3000", description="Address people type to reach the website"
    )
    data_folder: Path = Field(default_factory=default_data_folder)

    # Files are kept in the data folder unless a bucket is given: https://host/bucket
    bucket_address: str | None = None
    bucket_region: str = "us-east-1"
    bucket_access_key_id: str | None = None
    bucket_secret_access_key: SecretStr | None = None

    vault_key_folder: Path | None = None
    liquibase_command: str | None = None
    tesseract_command: str | None = None

    api_host: str = "127.0.0.1"
    api_port: int = 8000
    metrics_port: int | None = None
    trusted_proxy_count: int = Field(default=0, ge=0, le=5)

    smtp_host: str | None = None
    smtp_port: int = 587
    smtp_username: str | None = None
    smtp_password: SecretStr | None = None
    smtp_security: Literal["starttls", "tls", "none"] = "starttls"
    mail_from: str | None = None

    # Payments are on when this key is given, and only then.
    paddle_api_key: SecretStr | None = None
    plans_file: Path = Path("plans.yaml")

    operator_name: str | None = None
    operator_contact: str | None = None
    operator_country: str | None = None

    max_file_mb: int = Field(default=50, ge=1, le=500)
    max_files_per_upload: int = Field(default=100, ge=1, le=1000)
    max_pages_per_file: int = Field(default=500, ge=1, le=5000)
    max_page_megapixels: int = Field(default=75, ge=1, le=200)
    monthly_pages_per_account: int | None = Field(default=None, ge=1)
    storage_mb_per_account: int | None = Field(default=None, ge=1)
    parallel_pages_per_account: int = Field(default=4, ge=1, le=64)

    worker_parallel_documents: int = Field(default=2, ge=1, le=64)
    sandbox_memory_mb: int = Field(default=2048, ge=256)
    sandbox_seconds: int = Field(default=120, ge=10)

    check_breached_passwords: bool = True
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    log_format: Literal["json", "console"] = "json"

    @model_validator(mode="after")
    def require_public_details(self) -> "Settings":
        if self.smtp_host and not self.mail_from:
            raise ValueError("FOLIOTEXT_MAIL_FROM is required when FOLIOTEXT_SMTP_HOST is set")
        if self.bucket_address and not (
            self.bucket_access_key_id and self.bucket_secret_access_key
        ):
            raise ValueError("FOLIOTEXT_BUCKET_ACCESS_KEY_ID and _SECRET_ACCESS_KEY are required")
        plans = REPOSITORY_ROOT / self.plans_file
        if self.paddle_api_key and not plans.is_file():
            raise ValueError(f"payments need a file with your plans: {plans}")
        if self.mode != "public":
            return self
        needed = {
            "FOLIOTEXT_SMTP_HOST": self.smtp_host,
            "FOLIOTEXT_OPERATOR_NAME": self.operator_name,
            "FOLIOTEXT_OPERATOR_CONTACT": self.operator_contact,
            "FOLIOTEXT_OPERATOR_COUNTRY": self.operator_country,
            "FOLIOTEXT_MONTHLY_PAGES_PER_ACCOUNT": self.monthly_pages_per_account,
            "FOLIOTEXT_STORAGE_MB_PER_ACCOUNT": self.storage_mb_per_account,
        }
        missing = [name for name, value in needed.items() if not value]
        if missing:
            raise ValueError("a public instance also needs " + ", ".join(missing))
        if not self.public_url.startswith("https://"):
            raise ValueError("FOLIOTEXT_PUBLIC_URL must start with https:// on a public instance")
        return self

    @property
    def sqlalchemy_url(self) -> str:
        return self.database_url.replace("postgresql://", "postgresql+psycopg://", 1)

    @property
    def files_folder(self) -> Path:
        return self.data_folder / "files"

    @property
    def engines_folder(self) -> Path:
        return self.data_folder / "engines"

    @property
    def vault_folder(self) -> Path:
        return self.vault_key_folder or self.data_folder / "vault"

    @property
    def mailbox_folder(self) -> Path:
        return self.data_folder / "mailbox"

    @property
    def max_file_bytes(self) -> int:
        return self.max_file_mb * 1024 * 1024


class SettingsProblem(Exception):
    """A setting is missing or wrong. The message names it without showing its value."""


@lru_cache
def get_settings() -> Settings:
    try:
        return Settings()  # type: ignore[call-arg]
    except ValidationError as error:
        lines = []
        for problem in error.errors(include_input=False, include_url=False):
            name = "_".join(str(part) for part in problem["loc"]).upper()
            lines.append(f"FOLIOTEXT_{name}: {problem['msg']}" if name else problem["msg"])
        raise SettingsProblem("\n".join(lines)) from None
