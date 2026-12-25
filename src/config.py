"""Application settings, loaded from the environment and the project's .env file."""

from pathlib import Path

from pydantic import Field, SecretStr, ValidationError, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class ConfigurationError(Exception):
    """Settings are missing or invalid."""


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env", env_file_encoding="utf-8", extra="ignore"
    )

    gemini_api_key: SecretStr = SecretStr("")
    gemini_model: str = Field(default="gemini-3.5-flash-lite", min_length=1)
    gemini_embedding_model: str = Field(default="gemini-embedding-001", min_length=1)
    # None omits the parameter: newer Gemini models deprecate it.
    temperature: float | None = Field(default=0.0, ge=0.0, le=2.0)
    max_retries: int = Field(default=3, ge=0, le=10)
    # Law excerpts given to the model per contract. A lease has about eight clauses, and each one
    # needs room for its own article.
    top_k: int = Field(default=12, ge=1, le=20)

    @field_validator("temperature", mode="before")
    @classmethod
    def _blank_means_unset(cls, value: object) -> object:
        return None if isinstance(value, str) and not value.strip() else value

    def require_api_key(self) -> str:
        key = self.gemini_api_key.get_secret_value().strip()
        if not key:
            raise ConfigurationError(
                "GEMINI_API_KEY is not set. Copy .env.example to .env and add your key."
            )
        return key


def load_settings() -> Settings:
    try:
        return Settings()
    except ValidationError as exc:
        # Report field names and reasons only, never the offending values.
        problems = "; ".join(
            f"{'.'.join(map(str, e['loc'])).upper()}: {e['msg']}" for e in exc.errors()
        )
        raise ConfigurationError(f"Invalid settings: {problems}") from None
