from __future__ import annotations

import pytest
from pydantic import ValidationError

from app.core.config import Settings


def test_default_local_ollama_config_is_valid() -> None:
    settings = Settings(_env_file=None)
    assert settings.privacy_mode == "local"
    assert settings.llm_provider == "ollama"
    assert settings.embedding_provider == "ollama"
    assert settings.pii_redaction_enabled is True


def test_local_mode_forbids_external_openai_llm() -> None:
    with pytest.raises(ValidationError, match="privacy_mode='local'"):
        Settings(
            _env_file=None,
            privacy_mode="local",
            llm_provider="openai",
            openai_api_key="sk-test-key",
        )


def test_local_mode_forbids_external_openai_embedding() -> None:
    with pytest.raises(ValidationError, match="privacy_mode='local'"):
        Settings(
            _env_file=None,
            privacy_mode="local",
            embedding_provider="openai",
            openai_api_key="sk-test-key",
        )


def test_external_provider_requires_pii_redaction_enabled() -> None:
    with pytest.raises(ValidationError, match="pii_redaction_enabled"):
        Settings(
            _env_file=None,
            privacy_mode="external_redacted",
            llm_provider="openai",
            pii_redaction_enabled=False,
            openai_api_key="sk-test-key",
        )


def test_external_provider_requires_api_key() -> None:
    with pytest.raises(ValidationError, match="OPENAI_API_KEY"):
        Settings(
            _env_file=None,
            privacy_mode="external_redacted",
            llm_provider="openai",
            pii_redaction_enabled=True,
            openai_api_key=None,
        )


def test_external_redacted_mode_with_key_succeeds_and_masks_secret() -> None:
    secret = "sk-super-secret-value"
    settings = Settings(
        _env_file=None,
        privacy_mode="external_redacted",
        llm_provider="openai",
        embedding_provider="ollama",
        pii_redaction_enabled=True,
        openai_api_key=secret,
    )
    assert settings.openai_api_key is not None
    assert secret not in repr(settings)
    assert secret not in repr(settings.openai_api_key)


def test_chunk_overlap_must_be_smaller_than_chunk_size() -> None:
    with pytest.raises(ValidationError, match="chunk_overlap_chars"):
        Settings(
            _env_file=None,
            chunk_size_chars=500,
            chunk_overlap_chars=500,
        )
