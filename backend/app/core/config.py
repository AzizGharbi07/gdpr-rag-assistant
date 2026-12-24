from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic import SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PrivacyMode = Literal["local", "external_redacted"]
ProviderType = Literal["ollama", "openai", "mock"]
LogFormat = Literal["console", "json"]


class Settings(BaseSettings):
    """Application settings with strict GDPR privacy guardrails enforced at startup."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "gdpr-rag-assistant"
    app_version: str = "0.1.0"
    app_env: str = "development"
    log_level: str = "INFO"
    log_format: LogFormat = "console"

    privacy_mode: PrivacyMode = "local"
    llm_provider: ProviderType = "ollama"
    embedding_provider: ProviderType = "ollama"
    pii_redaction_enabled: bool = True

    ollama_base_url: str = "http://ollama:11434"
    ollama_chat_model: str = "llama3.2:3b"
    ollama_embed_model: str = "nomic-embed-text"

    openai_base_url: str = "https://api.openai.com/v1"
    openai_api_key: SecretStr | None = None
    openai_chat_model: str = "gpt-4o-mini"
    openai_embed_model: str = "text-embedding-3-small"

    embedding_dimension: int = 768

    database_url: str = "postgresql+psycopg://rag_app:change_me_app@localhost:5432/gdpr_rag"
    migration_database_url: str | None = None

    cors_origins: list[str] = ["http://localhost:5173"]

    @model_validator(mode="after")
    def validate_gdpr_guardrails(self) -> Settings:
        uses_external = self.llm_provider == "openai" or self.embedding_provider == "openai"

        if self.privacy_mode == "local" and uses_external:
            raise ValueError("External OpenAI provider is forbidden when privacy_mode='local'.")

        if uses_external and not self.pii_redaction_enabled:
            raise ValueError("pii_redaction_enabled must be True when using an external provider.")

        if uses_external and (
            self.openai_api_key is None or not self.openai_api_key.get_secret_value().strip()
        ):
            raise ValueError("OPENAI_API_KEY is required when using the external OpenAI provider.")

        return self


@lru_cache
def get_settings() -> Settings:
    """Return cached application settings instance."""
    return Settings()
