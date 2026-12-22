"""Application settings and training configuration validation."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Fail-fast runtime configuration loaded from environment / .env."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # Application Runtime
    app_env: Literal["development", "production", "test"]
    app_host: str = Field(min_length=1)
    app_port: int = Field(ge=1, le=65535)
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"]

    # Model & Inference
    model_path: Path
    decision_threshold: float = Field(gt=0.0, lt=1.0)
    max_concurrent_inferences: int = Field(ge=1)

    # Media Upload & Preprocessing Limits
    max_image_mb: int = Field(ge=1, le=50)
    max_video_mb: int = Field(ge=1, le=250)
    max_video_frames: int = Field(ge=1, le=64)
    face_padding_ratio: float = Field(ge=0.0, le=0.5)
    min_face_size_px: int = Field(ge=16)

    # Artifacts & Paths
    metrics_path: Path
    plots_dir: Path
    temp_upload_dir: Path = Path(".tmp_uploads")
    cors_origins: str = ""

    @field_validator("app_host", mode="before")
    @classmethod
    def _validate_non_empty_host(cls, value: object) -> object:
        if isinstance(value, str):
            stripped = value.strip()
            if not stripped:
                raise ValueError("app_host must be a non-empty string")
            return stripped
        return value

    @field_validator("model_path", "metrics_path", "plots_dir", "temp_upload_dir", mode="before")
    @classmethod
    def _validate_non_empty_path(cls, value: object) -> object:
        if isinstance(value, str):
            stripped = value.strip()
            if not stripped:
                raise ValueError("Path setting must be a non-empty string")
            return stripped
        return value

    @property
    def cors_origins_list(self) -> list[str]:
        """Return normalized non-empty CORS origins from comma-separated config."""
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached application settings validated from environment/.env."""
    return Settings()


class SplitRatios(BaseModel):
    """Dataset train/validation/test split fractions."""

    train: float = Field(gt=0.0, lt=1.0)
    val: float = Field(gt=0.0, lt=1.0)
    test: float = Field(gt=0.0, lt=1.0)


class TrainingConfig(BaseModel):
    """Validated model architecture and training hyperparameters from YAML."""

    image_size: int = Field(ge=1)
    patch_size: int = Field(ge=1)
    vit_embed_dim: int = Field(ge=1)
    vit_num_heads: int = Field(ge=1)
    vit_num_layers: int = Field(ge=1)
    vit_mlp_dim: int = Field(ge=1)
    vit_dropout: float = Field(ge=0.0, lt=1.0)
    fusion_dense_units: int = Field(ge=1)
    fusion_dropout: float = Field(ge=0.0, lt=1.0)
    cnn_weights: Literal["imagenet"] | None = "imagenet"
    freeze_cnn_backbone: bool = True
    batch_size: int = Field(ge=1)
    epochs: int = Field(ge=1)
    learning_rate: float = Field(gt=0.0)
    early_stopping_patience: int = Field(ge=1)
    reduce_lr_patience: int = Field(ge=1)
    seed: int = 42
    split_ratios: SplitRatios

    @model_validator(mode="after")
    def _validate_architecture_and_splits(self) -> "TrainingConfig":
        if self.image_size % self.patch_size != 0:
            raise ValueError("image_size must be evenly divisible by patch_size")
        if self.vit_embed_dim % self.vit_num_heads != 0:
            raise ValueError("vit_embed_dim must be evenly divisible by vit_num_heads")
        total = self.split_ratios.train + self.split_ratios.val + self.split_ratios.test
        if abs(total - 1.0) >= 1e-6:
            raise ValueError(f"split_ratios must sum to 1.0 (got {total})")
        return self


def load_training_config(path: Path) -> TrainingConfig:
    """Load and validate training YAML configuration from disk."""
    if not path.is_file():
        raise FileNotFoundError(f"Training config file not found: {path}")
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Training config root must be a YAML mapping: {path}")
    return TrainingConfig.model_validate(raw)
