"""Unit tests for runtime Settings and TrainingConfig validation."""

from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from src.config import Settings, get_settings, load_training_config

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_settings_loads_valid_env(valid_env: dict[str, str]) -> None:
    """All required env vars load cleanly with expected defaults for optional fields."""
    settings = get_settings()
    assert settings.app_env == "test"
    assert settings.app_host == "127.0.0.1"
    assert settings.app_port == 8000
    assert settings.log_level == "INFO"
    assert settings.model_path == Path(valid_env["MODEL_PATH"])
    assert settings.decision_threshold == 0.5
    assert settings.max_concurrent_inferences == 2
    assert settings.max_image_mb == 10
    assert settings.max_video_mb == 50
    assert settings.max_video_frames == 16
    assert settings.face_padding_ratio == 0.2
    assert settings.min_face_size_px == 30
    assert settings.metrics_path == Path(valid_env["METRICS_PATH"])
    assert settings.plots_dir == Path(valid_env["PLOTS_DIR"])
    assert settings.temp_upload_dir == Path(".tmp_uploads")
    assert settings.cors_origins_list == []


def test_settings_parses_cors_origins_list(
    valid_env: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Comma-separated CORS_ORIGINS parses cleanly and ignores blank entries."""
    monkeypatch.setenv("CORS_ORIGINS", " http://127.0.0.1:8000 , , http://localhost:8000 ")
    settings = Settings(_env_file=None)
    assert settings.cors_origins_list == ["http://127.0.0.1:8000", "http://localhost:8000"]


def test_env_example_matches_settings_schema(monkeypatch: pytest.MonkeyPatch) -> None:
    """The checked-in .env.example parses cleanly through Settings."""
    for key in [
        "APP_ENV",
        "APP_HOST",
        "APP_PORT",
        "LOG_LEVEL",
        "MODEL_PATH",
        "DECISION_THRESHOLD",
        "MAX_CONCURRENT_INFERENCES",
        "MAX_IMAGE_MB",
        "MAX_VIDEO_MB",
        "MAX_VIDEO_FRAMES",
        "FACE_PADDING_RATIO",
        "MIN_FACE_SIZE_PX",
        "METRICS_PATH",
        "PLOTS_DIR",
        "TEMP_UPLOAD_DIR",
        "CORS_ORIGINS",
    ]:
        monkeypatch.delenv(key, raising=False)

    env_example = REPO_ROOT / ".env.example"
    settings = Settings(_env_file=env_example)
    assert settings.app_env == "development"
    assert settings.cors_origins_list == ["http://127.0.0.1:8000", "http://localhost:8000"]


@pytest.mark.parametrize(
    "missing_key",
    [
        "APP_ENV",
        "APP_HOST",
        "APP_PORT",
        "LOG_LEVEL",
        "MODEL_PATH",
        "DECISION_THRESHOLD",
        "MAX_CONCURRENT_INFERENCES",
        "MAX_IMAGE_MB",
        "MAX_VIDEO_MB",
        "MAX_VIDEO_FRAMES",
        "FACE_PADDING_RATIO",
        "MIN_FACE_SIZE_PX",
        "METRICS_PATH",
        "PLOTS_DIR",
    ],
)
def test_settings_fails_fast_when_required_var_missing(
    valid_env: dict[str, str], monkeypatch: pytest.MonkeyPatch, missing_key: str
) -> None:
    """Missing any required env var must raise ValidationError."""
    monkeypatch.delenv(missing_key, raising=False)
    with pytest.raises(ValidationError):
        Settings(_env_file=None)


@pytest.mark.parametrize("bad_threshold", ["0.0", "1.0", "1.2", "-0.1"])
def test_settings_rejects_invalid_decision_threshold(
    valid_env: dict[str, str], monkeypatch: pytest.MonkeyPatch, bad_threshold: str
) -> None:
    """DECISION_THRESHOLD must lie strictly within (0.0, 1.0)."""
    monkeypatch.setenv("DECISION_THRESHOLD", bad_threshold)
    with pytest.raises(ValidationError):
        Settings(_env_file=None)


@pytest.mark.parametrize(
    ("key", "bad_value"),
    [
        ("APP_ENV", "staging"),
        ("APP_HOST", "   "),
        ("APP_PORT", "0"),
        ("APP_PORT", "70000"),
        ("LOG_LEVEL", "TRACE"),
        ("MODEL_PATH", "   "),
        ("MAX_CONCURRENT_INFERENCES", "0"),
        ("MAX_IMAGE_MB", "51"),
        ("MAX_VIDEO_MB", "251"),
        ("MAX_VIDEO_FRAMES", "65"),
        ("FACE_PADDING_RATIO", "0.6"),
        ("MIN_FACE_SIZE_PX", "8"),
        ("METRICS_PATH", ""),
        ("PLOTS_DIR", "  "),
    ],
)
def test_settings_rejects_out_of_range_or_empty_values(
    valid_env: dict[str, str], monkeypatch: pytest.MonkeyPatch, key: str, bad_value: str
) -> None:
    """Constraint violations on env vars must fail fast with ValidationError."""
    monkeypatch.setenv(key, bad_value)
    with pytest.raises(ValidationError):
        Settings(_env_file=None)


def test_load_training_config_valid() -> None:
    """The checked-in configs/training.yaml loads and validates cleanly."""
    cfg = load_training_config(REPO_ROOT / "configs" / "training.yaml")
    assert cfg.image_size == 224
    assert cfg.patch_size == 16
    assert cfg.vit_embed_dim == 128
    assert cfg.vit_num_heads == 4
    assert cfg.cnn_weights == "imagenet"
    assert cfg.freeze_cnn_backbone is True
    assert abs(cfg.split_ratios.train + cfg.split_ratios.val + cfg.split_ratios.test - 1.0) < 1e-6


def _write_yaml(path: Path, data: dict[str, object]) -> Path:
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return path


def _base_training_dict() -> dict[str, object]:
    return yaml.safe_load((REPO_ROOT / "configs" / "training.yaml").read_text(encoding="utf-8"))


def test_training_config_rejects_non_divisible_patch_size(tmp_path: Path) -> None:
    """image_size must be divisible by patch_size."""
    data = _base_training_dict()
    data["patch_size"] = 15
    cfg_path = _write_yaml(tmp_path / "bad_patch.yaml", data)
    with pytest.raises(ValidationError, match="patch_size"):
        load_training_config(cfg_path)


def test_training_config_rejects_non_divisible_vit_heads(tmp_path: Path) -> None:
    """vit_embed_dim must be divisible by vit_num_heads."""
    data = _base_training_dict()
    data["vit_num_heads"] = 5
    cfg_path = _write_yaml(tmp_path / "bad_heads.yaml", data)
    with pytest.raises(ValidationError, match="vit_num_heads"):
        load_training_config(cfg_path)


def test_training_config_rejects_invalid_split_sum(tmp_path: Path) -> None:
    """split_ratios must sum to 1.0."""
    data = _base_training_dict()
    data["split_ratios"] = {"train": 0.7, "val": 0.2, "test": 0.2}
    cfg_path = _write_yaml(tmp_path / "bad_splits.yaml", data)
    with pytest.raises(ValidationError, match="sum to 1.0"):
        load_training_config(cfg_path)


def test_training_config_missing_file_raises(tmp_path: Path) -> None:
    """Missing YAML config raises FileNotFoundError."""
    with pytest.raises(FileNotFoundError):
        load_training_config(tmp_path / "nonexistent.yaml")
