"""Shared pytest fixtures for the deepfake-detector test suite."""

from collections.abc import Iterator

import pytest

from src.config import get_settings

REQUIRED_ENV_VARS: dict[str, str] = {
    "APP_ENV": "test",
    "APP_HOST": "127.0.0.1",
    "APP_PORT": "8000",
    "LOG_LEVEL": "INFO",
    "MODEL_PATH": "artifacts/models/hybrid_best.keras",
    "DECISION_THRESHOLD": "0.5",
    "MAX_CONCURRENT_INFERENCES": "2",
    "MAX_IMAGE_MB": "10",
    "MAX_VIDEO_MB": "50",
    "MAX_VIDEO_FRAMES": "16",
    "FACE_PADDING_RATIO": "0.2",
    "MIN_FACE_SIZE_PX": "30",
    "METRICS_PATH": "artifacts/metrics/comparison.json",
    "PLOTS_DIR": "artifacts/plots",
}


@pytest.fixture
def valid_env(monkeypatch: pytest.MonkeyPatch) -> Iterator[dict[str, str]]:
    """Inject a complete valid set of required Settings env vars."""
    for key, value in REQUIRED_ENV_VARS.items():
        monkeypatch.setenv(key, value)
    monkeypatch.delenv("TEMP_UPLOAD_DIR", raising=False)
    monkeypatch.delenv("CORS_ORIGINS", raising=False)
    get_settings.cache_clear()
    yield dict(REQUIRED_ENV_VARS)
    get_settings.cache_clear()
