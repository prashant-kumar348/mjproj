# DeepFake Detection using CNN and Vision Transformers — Execution Blueprint (`plan.md`)

## 0. Agent Execution Protocol

1. **Strict Phase Order:** Execute phases in exact numerical order (`Phase 1` → `Phase 6`). Do not start the next phase until the current phase's Verification Gate passes.
2. **Scope Discipline:** Do not refactor unrelated files, invent features outside this blueprint, or install unapproved libraries. Do not modify `plan.md` except to mark completed tasks `- [x]` and append rows to **Section 6**.
3. **Fail-Fast Configuration:** Validate all environment variables and YAML configs at startup via Pydantic. Never inject silent fallback secrets, mock predictions, or dummy weights to make runtime endpoints appear healthy.
4. **Zero Hacks & Zero Gate-Gaming:** Never suppress type/lint/runtime errors with `# type: ignore`, `# noqa`, bare `except:`, or disabled tests. Never weaken assertions or lower coverage/test expectations to pass a Verification Gate.
5. **Failure & Retry Cap:** If a Verification Gate fails, inspect the traceback/output, fix the root cause (maximum **2 attempts** per phase), and re-run the full Verification Gate. If it still fails after 2 attempts, **stop immediately**, log the blocker in Section 6, and report the failure rather than proceeding.
6. **Checkbox Integrity:** Mark a phase's tasks `- [x]` **only after** that phase's Verification Gate passes cleanly. Record any unavoidable package or API deviation in Section 6.

---

## 1. Architecture & Tech Stack

### Scope Summary
Build a local-first, automated **DeepFake Detection** system that classifies uploaded face images and video frames as **REAL** or **DEEPFAKE** with a confidence score by fusing local features from a Convolutional Neural Network (**EfficientNetB0**) and global features from a **Vision Transformer (ViT)**. The repo delivers:
1. **Data & Preprocessing Pipeline:** Video frame extraction, OpenCV Haar Cascade face detection with 20% bounding-box padding, largest-face selection, resizing to `224×224×3`, normalization to `[0.0, 1.0]`, and leakage-free video-ID-grouped train/val/test splitting.
2. **Model Suite (Training & Comparison):** Three Keras 3 architectures—**CNN-only** (`EfficientNetB0`), **ViT-only** (custom patch-16 Transformer encoder), and **Hybrid CNN + ViT** (parallel concatenation fusion)—plus CLI scripts for training, test evaluation (Accuracy, Precision, Recall, F1-score, Confusion Matrix), and Matplotlib comparison plots.
3. **Inference Web Application:** Single-process **FastAPI** backend serving REST APIs and a static vanilla **HTML/CSS/JS** frontend for uploading images/videos, viewing Real/DeepFake predictions (including per-frame video breakdowns), and viewing saved model comparison metrics/plots.

### Non-Goals / Deferred from Source Docs (DO NOT IMPLEMENT)
- Audio-based deepfake detection.
- Identification or multi-class classification of the specific manipulation method (e.g., Deepfakes vs. Face2Face vs. FaceSwap).
- User authentication, accounts, roles, or persistent databases (uploads are ephemeral and deleted immediately after inference).
- Cloud deployment, Docker/Kubernetes orchestration, or distributed GPU training pipelines.

### Data-Flow Overview
```text
[Browser: HTML/CSS/JS]
   │  POST /api/predict (multipart image/video)
   ▼
[FastAPI Validator] ──► Check extension, magic bytes, size cap (10 MB img / 50 MB vid)
   │                    Stream to isolated temp file (deleted in finally block)
   ▼
[Preprocessor (OpenCV)] ──► Video: uniform sample <= 16 frames | Image: 1 frame
   │                        Haar Cascade face detect -> largest face + 20% pad
   │                        Resize 224x224 RGB -> float32 [0.0, 1.0]
   │                        (0 faces detected -> HTTP 422 no_face_detected)
   ▼
[DetectorService (Threadpool + Semaphore)]
   ├──► CNNModel (Rescaling 255 -> EfficientNetB0 avg pool) ──► 1280-d local vector
   └──► VisionTransformer (16x16 patches -> 4x Encoder -> GAP) ──► 128-d global vector
                                      │
                                      ▼
                     [Concatenate (1408-d) -> Dense(256, ReLU) -> Dropout(0.4) -> Sigmoid]
                                      │
                                      ▼
                     Mean fake_probability across face-detected frames
                     Threshold (>= 0.5 -> DEEPFAKE, else REAL) + confidence score
                                      │
                                      ▼
                     JSON Prediction Response ──► Render verdict, meter & frame table
```

### Runtime, Shell & Key Libraries (Major Versions Only)
Install dependencies via `uv add` (and `uv add --dev` for dev tools); do not hardcode unverified patch versions.
- **OS & Shell:** Windows 10/11, **Windows PowerShell** (avoid Bash-only `&&` chaining in Verification Gates; execute commands sequentially).
- **Runtime & Package Manager:** **Python 3.12**, **`uv`**.
- **Core Libraries:**
  - `tensorflow` (2.x; includes Keras 3.x — runs on CPU locally on native Windows; GPU training runs on Colab/Kaggle/Linux CUDA)
  - `opencv-python` (4.x; bundles `cv2.data.haarcascades`)
  - `numpy` (2.x or TF-compatible 1.x/2.x resolved by `uv`)
  - `pandas` (2.x)
  - `scikit-learn` (1.x)
  - `matplotlib` (3.x; use non-interactive `Agg` backend)
  - `pyyaml` (6.x)
  - `fastapi` (0.x latest)
  - `uvicorn` (0.x latest, with `standard` extra)
  - `python-multipart` (0.x latest)
  - `pydantic` (2.x) and `pydantic-settings` (2.x)
- **Dev & Verification Libraries:**
  - `pytest` (8.x)
  - `httpx` (0.x latest; required by FastAPI `TestClient`)
  - `ruff` (0.x latest)

### Manual Prerequisites (User-Supplied Outside Agent Execution)
- **Before Local Server Run (Phase 6 live demo):** Copy `.env.example` to `.env`.
- **Before Real Model Training & Live Inference:** Obtain a benchmark dataset (e.g., FaceForensics++, Celeb-DF, or a Kaggle deepfake subset) and place files under `data/raw/real/` and `data/raw/fake/`, run preprocessing/training (recommended on Google Colab/Kaggle GPU), and place the trained `.keras` model at the path configured in `MODEL_PATH`. Until weights exist, `/api/predict` intentionally returns HTTP `503` (`model_not_ready`).
- **Pretrained ImageNet Weights:** Running `train.py` with `cnn_weights: "imagenet"` requires internet access on first run to download Keras `EfficientNetB0` weights. Automated tests must always pass `cnn_weights=None` so tests run fully offline.

### `.env.example` Contract
All variables below are **REQUIRED** unless marked `(optional)`. `src/config.py` must fail fast with `pydantic.ValidationError` if any required variable is missing or violates its constraint.

```dotenv
# === Application Runtime ===
APP_ENV=development                          # REQUIRED: one of development | production | test
APP_HOST=127.0.0.1                           # REQUIRED: non-empty bind host
APP_PORT=8000                                # REQUIRED: integer 1..65535
LOG_LEVEL=INFO                               # REQUIRED: DEBUG | INFO | WARNING | ERROR

# === Model & Inference ===
MODEL_PATH=artifacts/models/hybrid_best.keras # REQUIRED: non-empty filesystem path (file may not exist yet -> 503 degraded mode)
DECISION_THRESHOLD=0.5                       # REQUIRED: float strictly within (0.0, 1.0)
MAX_CONCURRENT_INFERENCES=2                  # REQUIRED: integer >= 1

# === Media Upload & Preprocessing Limits ===
MAX_IMAGE_MB=10                              # REQUIRED: integer 1..50
MAX_VIDEO_MB=50                              # REQUIRED: integer 1..250
MAX_VIDEO_FRAMES=16                          # REQUIRED: integer 1..64
FACE_PADDING_RATIO=0.2                       # REQUIRED: float in [0.0, 0.5]
MIN_FACE_SIZE_PX=30                          # REQUIRED: integer >= 16

# === Artifacts & Paths ===
METRICS_PATH=artifacts/metrics/comparison.json # REQUIRED: non-empty path
PLOTS_DIR=artifacts/plots                      # REQUIRED: non-empty directory path
TEMP_UPLOAD_DIR=.tmp_uploads                   # OPTIONAL (default: .tmp_uploads)
CORS_ORIGINS=[http://127.0.0.1:8000](http://127.0.0.1:8000),http://localhost:8000 # OPTIONAL (comma-separated origins; empty disables extra CORS)
```

---

## 2. Directory & File Structure

```text
deepfake-detector/
├── pyproject.toml                         [CREATE]
├── .env.example                           [CREATE]
├── .gitignore                             [CREATE]
├── README.md                              [CREATE]
├── configs/
│   └── training.yaml                      [CREATE]
├── data/
│   ├── raw/                               [CREATE] (gitignored contents; user puts real/ and fake/)
│   └── processed/                         [CREATE] (gitignored generated crops + manifest.csv)
├── artifacts/
│   ├── models/                            [CREATE] (gitignored .keras checkpoints)
│   ├── metrics/                           [CREATE] (gitignored JSON histories & comparison.json)
│   └── plots/                             [CREATE] (gitignored PNG plots)
├── src/
│   ├── __init__.py                        [CREATE]
│   ├── config.py                          [CREATE]
│   ├── schemas.py                         [CREATE]
│   ├── exceptions.py                      [CREATE]
│   ├── preprocessing/
│   │   ├── __init__.py                    [CREATE]
│   │   └── preprocessor.py                [CREATE]
│   ├── data/
│   │   ├── __init__.py                    [CREATE]
│   │   ├── prepare_dataset.py             [CREATE]
│   │   └── dataset_loader.py              [CREATE]
│   ├── models/
│   │   ├── __init__.py                    [CREATE]
│   │   ├── cnn_branch.py                  [CREATE]
│   │   ├── vit_branch.py                  [CREATE]
│   │   └── classifier.py                  [CREATE]
│   ├── training/
│   │   ├── __init__.py                    [CREATE]
│   │   ├── train.py                       [CREATE]
│   │   └── evaluate.py                    [CREATE]
│   ├── services/
│   │   ├── __init__.py                    [CREATE]
│   │   └── detector_service.py            [CREATE]
│   └── api/
│       ├── __init__.py                    [CREATE]
│       ├── validators.py                  [CREATE]
│       ├── routes.py                      [CREATE]
│       └── main.py                        [CREATE]
├── frontend/
│   ├── index.html                         [CREATE]
│   └── static/
│       ├── styles.css                     [CREATE]
│       └── app.js                         [CREATE]
└── tests/
    ├── __init__.py                        [CREATE]
    ├── conftest.py                        [CREATE]
    ├── test_config.py                     [CREATE]
    ├── test_preprocessor.py               [CREATE]
    ├── test_models.py                     [CREATE]
    ├── test_training_pipeline.py          [CREATE]
    ├── test_api.py                        [CREATE]
    └── test_e2e_smoke.py                  [CREATE]
```

---

## 3. Data Models, Schema & API Contracts

### 3.1 Configuration & Dataset File Contracts

**`configs/training.yaml` schema (`TrainingConfig` Pydantic model):**
```yaml
image_size: 224
patch_size: 16
vit_embed_dim: 128
vit_num_heads: 4
vit_num_layers: 4
vit_mlp_dim: 256
vit_dropout: 0.1
fusion_dense_units: 256
fusion_dropout: 0.4
cnn_weights: "imagenet"     # "imagenet" | null
freeze_cnn_backbone: true
batch_size: 16
epochs: 20
learning_rate: 0.0003
early_stopping_patience: 5
reduce_lr_patience: 3
seed: 42
split_ratios:
  train: 0.70
  val: 0.15
  test: 0.15
```
*Validation rules:* `image_size % patch_size == 0`, `vit_embed_dim % vit_num_heads == 0`, `abs(train + val + test - 1.0) < 1e-6`, `batch_size >= 1`, `epochs >= 1`, `learning_rate > 0`.

**`data/processed/manifest.csv` columns:**
`crop_path,source_path,source_id,label,label_int,split,frame_index`
- `label`: `"real"` or `"fake"`
- `label_int`: `0` (`real`) or `1` (`fake`)
- `split`: `"train"`, `"val"`, or `"test"`
- Constraint: Every unique `source_id` must appear in **exactly one** split (zero cross-split frame leakage).

### 3.2 Pydantic Schemas (`src/schemas.py`)
Aligned with the UML Class Diagram (`Media`, `Prediction`) and API responses:

```python
from typing import Literal
from pydantic import BaseModel, Field

MediaType = Literal["image", "video"]
PredictionLabel = Literal["REAL", "DEEPFAKE"]
ModelVariant = Literal["cnn", "vit", "hybrid"]

class Media(BaseModel):
    file_name: str
    file_type: MediaType
    mime_type: str
    size_bytes: int = Field(gt=0)

class FramePrediction(BaseModel):
    frame_index: int = Field(ge=0)
    timestamp_sec: float = Field(ge=0.0)
    fake_probability: float = Field(ge=0.0, le=1.0)
    label: PredictionLabel

class Prediction(BaseModel):
    label: PredictionLabel
    confidence: float = Field(ge=0.0, le=1.0)
    fake_probability: float = Field(ge=0.0, le=1.0)
    threshold: float = Field(gt=0.0, lt=1.0)
    media: Media
    frames_sampled: int = Field(ge=1)
    faces_detected: int = Field(ge=1)
    frame_results: list[FramePrediction]
    processing_time_ms: float = Field(ge=0.0)

class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    model_loaded: bool
    model_path: str
    model_error: str | None = None
    decision_threshold: float

class ErrorResponse(BaseModel):
    error_code: str
    message: str
    details: dict[str, object] | None = None

class ModelMetrics(BaseModel):
    model_name: ModelVariant
    accuracy: float = Field(ge=0.0, le=1.0)
    precision: float = Field(ge=0.0, le=1.0)
    recall: float = Field(ge=0.0, le=1.0)
    f1_score: float = Field(ge=0.0, le=1.0)
    confusion_matrix: list[list[int]]  # 2x2 [[TN, FP], [FN, TP]]
    samples_evaluated: int = Field(ge=1)
    confusion_matrix_plot: str | None = None

class ComparisonReport(BaseModel):
    evaluated_at: str  # ISO-8601 UTC timestamp
    threshold: float
    models: list[ModelMetrics]
    comparison_plot: str | None = None
```

### 3.3 Core Class & Function Signatures (UML Mapping)

- **`src/preprocessing/preprocessor.py` — `Preprocessor`:**
  - `__init__(self, image_size: int = 224, padding_ratio: float = 0.2, min_face_size: int = 30, max_video_frames: int = 16) -> None`
  - `detect_face(self, bgr_image: np.ndarray) -> tuple[int, int, int, int] | None` *(returns `(x, y, w, h)` of largest detected face, or `None`)*
  - `crop_and_resize(self, bgr_image: np.ndarray, bbox: tuple[int, int, int, int]) -> np.ndarray` *(applies `padding_ratio` clamped to bounds, converts BGR→RGB, resizes to `(image_size, image_size)`, normalizes to `float32` in `[0.0, 1.0]`)*
  - `extract_video_frames(self, video_path: Path) -> list[tuple[int, float, np.ndarray]]` *(returns up to `max_video_frames` uniformly sampled `(frame_index, timestamp_sec, bgr_frame)` tuples)*
  - `preprocess_image(self, image_path: Path) -> np.ndarray` *(shape `(1, 224, 224, 3)`, raises `CorruptedMediaError` or `NoFaceDetectedError`)*
  - `preprocess_video(self, video_path: Path) -> tuple[np.ndarray, list[tuple[int, float]], int]` *(returns `(face_batch_array, detected_frame_meta, total_frames_sampled)`, raises `CorruptedMediaError` or `NoFaceDetectedError`)*

- **`src/models/cnn_branch.py` — `CNNModel`:**
  - `__init__(self, image_size: int = 224, weights: str | None = "imagenet", freeze_backbone: bool = True) -> None`
  - `extract_features(self, inputs: keras.KerasTensor) -> keras.KerasTensor` *(applies `Rescaling(255.0)` then `EfficientNetB0(include_top=False, pooling="avg")` → shape `(None, 1280)`)*

- **`src/models/vit_branch.py` — `VisionTransformer` + Serializable Layers:**
  - `@keras.saving.register_keras_serializable(package="deepfake") class PatchEmbedding(keras.layers.Layer)` (`image_size`, `patch_size`, `embed_dim`)
  - `@keras.saving.register_keras_serializable(package="deepfake") class TransformerEncoderBlock(keras.layers.Layer)` (`embed_dim`, `num_heads`, `mlp_dim`, `dropout_rate`)
  - `VisionTransformer.__init__(self, image_size: int = 224, patch_size: int = 16, embed_dim: int = 128, num_heads: int = 4, num_layers: int = 4, mlp_dim: int = 256, dropout_rate: float = 0.1) -> None`
  - `VisionTransformer.extract_features(self, inputs: keras.KerasTensor) -> keras.KerasTensor` *(returns `(None, embed_dim)` via `LayerNormalization` + `GlobalAveragePooling1D`)*

- **`src/models/classifier.py` — `Classifier`:**
  - `build_model(variant: ModelVariant, config: TrainingConfig) -> keras.Model` *(builds `"cnn"`, `"vit"`, or `"hybrid"` with `Dense(fusion_dense_units, activation="relu") -> Dropout(fusion_dropout) -> Dense(1, activation="sigmoid")`, compiled with `Adam(learning_rate)` and `BinaryCrossentropy()`)*
  - `load_model(model_path: Path) -> keras.Model` *(imports custom ViT layers before `keras.models.load_model`)*
  - `predict_probabilities(model: keras.Model, batch: np.ndarray) -> list[float]` *(runs inference and returns Python floats in `[0.0, 1.0]`)*
  - `classify_probability(fake_probability: float, threshold: float) -> tuple[PredictionLabel, float]` *(returns `("DEEPFAKE", fake_probability)` if `fake_probability >= threshold` else `("REAL", 1.0 - fake_probability)`)*

### 3.4 HTTP API Endpoints (`src/api/routes.py` & `src/api/main.py`)
All endpoints have **Auth: None** (local single-user tool per Non-Goals).

| Method & Path | Request Shape | Success Response | Error Status Codes (`ErrorResponse`) |
| :--- | :--- | :--- | :--- |
| `GET /` | None | `200 OK` (`text/html`) serving `frontend/index.html` | `500` if static index missing |
| `GET /api/health` | None | `200 OK` → `HealthResponse` (`status: "ok"` if loaded else `"degraded"`) | None |
| `POST /api/predict` | `multipart/form-data` with field `file` (UploadFile: `.jpg/.jpeg/.png/.webp` ≤ 10 MB OR `.mp4/.avi/.mov/.webm` ≤ 50 MB) | `200 OK` → `Prediction` | `400` (`empty_file` / `corrupted_media`), `413` (`file_too_large`), `415` (`unsupported_media_type`), `422` (`no_face_detected` or missing `file` field), `503` (`model_not_ready` / `server_busy`), `500` (`internal_error`) |
| `GET /api/metrics` | None | `200 OK` → `ComparisonReport` loaded from `METRICS_PATH` | `404` (`metrics_not_found`), `500` (`metrics_corrupted`) |
| `GET /api/metrics/plots/{filename}` | Path param `filename` (`^[a-zA-Z0-9_\-]+\.png$`) | `200 OK` (`image/png`) from `PLOTS_DIR` | `400` (`invalid_filename`), `404` (`plot_not_found`) |

---

## 4. Core Logic, Security & Edge Cases

### Validation & Upload Security (`src/api/validators.py`)
1. **Extension & Media Type Allowlist:**
   - Image extensions: `{".jpg", ".jpeg", ".png", ".webp"}` → cap `MAX_IMAGE_MB * 1024 * 1024` bytes.
   - Video extensions: `{".mp4", ".avi", ".mov", ".webm"}` → cap `MAX_VIDEO_MB * 1024 * 1024` bytes.
   - Any other extension → `415 Unsupported Media Type` (`unsupported_media_type`).
2. **Magic-Byte Verification (inspect first 12 bytes before OpenCV decode):**
   - JPEG: `header.startswith(b"\xff\xd8\xff")`
   - PNG: `header.startswith(b"\x89PNG\r\n\x1a\n")`
   - WEBP: `header[:4] == b"RIFF" and header[8:12] == b"WEBP"`
   - MP4 / MOV: `len(header) >= 8 and header[4:8] == b"ftyp"`
   - AVI: `header[:4] == b"RIFF" and header[8:12] == b"AVI "`
   - WEBM: `header.startswith(b"\x1a\x45\xdf\xa3")`
   - Mismatch between extension and header signature → `415` (`unsupported_media_type`).
3. **Chunked Size Enforcement & Path Safety:**
   - Never call `await file.read()` unbounded into memory. Stream in `1 MB` chunks to a `uuid4`-named file inside `TEMP_UPLOAD_DIR` (never trust user-supplied filename for disk paths).
   - Abort immediately with `413` (`file_too_large`) if cumulative bytes exceed the cap; reject 0-byte uploads with `400` (`empty_file`).
   - Wrap temp file lifecycle in an async/sync context manager that **always unlinks** the temp file in `finally`, even on errors.
4. **Plot Serving Path-Traversal Protection:**
   - Validate `filename` against `^[a-zA-Z0-9_\-]+\.png$` and verify `resolved_path.parent == plots_dir.resolve()`; reject violations with `400` (`invalid_filename`).

### Inference, Concurrency & Edge Cases
- **Degraded Startup (Missing Weights):** If `MODEL_PATH` does not exist or fails to load during FastAPI lifespan startup, log the error, set `model_loaded = False`, keep the app running so `GET /` and `GET /api/health` work, and reject `POST /api/predict` with HTTP `503` (`model_not_ready`).
- **Concurrency & Non-Blocking Event Loop:** Guard TensorFlow inference with an `asyncio.Semaphore(settings.max_concurrent_inferences)` using `asyncio.wait_for(..., timeout=0.5)` (or non-blocking acquire returning `503` `server_busy` when saturated? Prefer waiting up to `30.0s` before returning `503` `server_busy`), and offload preprocessing + `model.predict` to a worker thread via `asyncio.to_thread(...)` so health checks remain responsive.
- **Face Detection Edge Cases:**
  - Convert frame to grayscale and apply `cv2.equalizeHist` before `CascadeClassifier.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(min_face_size, min_face_size))`.
  - If multiple faces exist in a frame, pick the single largest bounding box (`w * h`).
  - Expand bbox by `FACE_PADDING_RATIO` on all four sides and clamp to `[0, width]` and `[0, height]`.
  - Video with unreadable/zero frames → `400` (`corrupted_media`). Video where `frames_sampled > 0` but `faces_detected == 0` → `422` (`no_face_detected`).
  - Video where `0 < faces_detected <= frames_sampled`: average `fake_probability` across face-detected frames only; report exact `frames_sampled`, `faces_detected`, and `frame_results`.
- **Dataset Split Integrity (`prepare_dataset.py`):**
  - Derive `source_id` from each raw file's relative stem (`f"{label}_{path.stem}"`) so all extracted frames from a single video share one `source_id`.
  - Use `GroupShuffleSplit` twice (`train` vs `temp`, then `val` vs `test`) with fixed `seed`; raise a `ValueError` if fewer than 3 distinct `source_id` groups exist per class or if any group overlaps splits.

### Frontend UI States (`frontend/static/app.js`)
- **Degraded / Missing Weights Banner:** On page load, call `GET /api/health`. If `model_loaded === false`, show a prominent warning banner explaining that trained weights are missing at `model_path` and disable the Analyze button.
- **Idle / File Selected:** Show drag-and-drop zone + file input (`accept="image/jpeg,image/png,image/webp,video/mp4,video/x-msvideo,video/quicktime,video/webm"`), client-side file size pre-check matching 10 MB / 50 MB limits, and local `URL.createObjectURL` preview (`<img>` or `<video controls>`), revoking prior object URLs to prevent memory leaks.
- **Loading State:** Disable submit & file picker, display spinner with `"Extracting faces & running CNN + ViT analysis..."`.
- **Success State:** Show color-coded `REAL` (green) or `DEEPFAKE` (red) verdict badge, percentage confidence bar, raw fake probability, faces detected / frames sampled, processing latency (`ms`), and—when `media.file_type === "video"`—a collapsible per-frame results table.
- **Error States:** Render actionable inline error alerts for `422` (`no_face_detected` — suggest a clearer front-facing image/video), `413` (size limit), `415` (unsupported format), `503` (model not ready / server busy), and network failures.
- **Model Comparison Panel:** On load, call `GET /api/metrics`. If `200`, render the CNN vs. ViT vs. Hybrid metrics table (Accuracy, Precision, Recall, F1) and `<img>` plots from `/api/metrics/plots/{filename}`. If `404`, display a clean empty state ("Run training & evaluation to populate model comparison metrics").

---

## 5. Phased Implementation Checklist

### Phase 1: Project Scaffolding, Config & Verification Tooling `[Recommended Level: Low]`
- [x] **CREATE `pyproject.toml`**: Initialize Python 3.12 `uv` project (`deepfake-detector`), declare core runtime dependencies (`tensorflow`, `opencv-python`, `numpy`, `pandas`, `scikit-learn`, `matplotlib`, `pyyaml`, `fastapi`, `uvicorn[standard]`, `python-multipart`, `pydantic`, `pydantic-settings`) and dev dependencies (`pytest`, `httpx`, `ruff`) using major version bounds only, plus `[tool.ruff]` and `[tool.pytest.ini_options]` settings.
- [x] **CREATE `.env.example`, `.gitignore`, `configs/training.yaml`, and empty directory markers** (`data/raw/.gitkeep`, `data/processed/.gitkeep`, `artifacts/models/.gitkeep`, `artifacts/metrics/.gitkeep`, `artifacts/plots/.gitkeep`): Match exact `.env.example` and `training.yaml` contracts in Sections 1 & 3; ignore `.env`, `.venv/`, `__pycache__/`, `.tmp_uploads/`, dataset media files, `.keras` weights, and generated metrics/plots while keeping `.gitkeep` files.
- [x] **CREATE package `__init__.py` files**: Create `src/__init__.py`, `src/preprocessing/__init__.py`, `src/data/__init__.py`, `src/models/__init__.py`, `src/training/__init__.py`, `src/services/__init__.py`, `src/api/__init__.py`, and `tests/__init__.py`.
- [x] **CREATE `src/config.py`**: Implement fail-fast `Settings(BaseSettings)` loading from `.env` / environment variables with all exact fields and constraints from Section 1 (plus helper `get_settings()`), and `TrainingConfig(BaseModel)` + `load_training_config(path: Path) -> TrainingConfig` validating `configs/training.yaml`.
- [x] **CREATE `tests/conftest.py` and `tests/test_config.py`**: Provide shared test env fixture injecting valid `Settings` env vars via `monkeypatch`, and test cases verifying valid config loading, fail-fast `ValidationError` on missing required env vars, invalid `DECISION_THRESHOLD` (e.g., `0.0` or `1.2`), invalid `training.yaml` patch divisibility, and split-ratio sum enforcement.

**Verification Gate:**
```powershell
uv sync --dev
uv run ruff check src tests
uv run pytest tests/test_config.py -v
```
*Pass criteria:* `uv sync --dev` resolves cleanly on Python 3.12; `ruff` reports 0 errors; all `tests/test_config.py` tests pass.

---

### Phase 2: Schemas, Exceptions & OpenCV Preprocessing Pipeline `[Recommended Level: Medium]`
- [ ] **CREATE `src/exceptions.py`**: Define `DeepFakeAppError(Exception)` base class with `error_code: str`, `status_code: int`, `details: dict[str, object] | None`, plus concrete subclasses `EmptyFileError` (`400`), `CorruptedMediaError` (`400`), `FileTooLargeError` (`413`), `UnsupportedMediaError` (`415`), `NoFaceDetectedError` (`422`), `ModelNotReadyError` (`503`), and `ServerBusyError` (`503`).
- [ ] **CREATE `src/schemas.py`**: Implement all Pydantic v2 models defined in Section 3.2 (`Media`, `FramePrediction`, `Prediction`, `HealthResponse`, `ErrorResponse`, `ModelMetrics`, `ComparisonReport`).
- [ ] **CREATE `src/preprocessing/preprocessor.py`**: Implement `Preprocessor` matching Section 3.3 using `cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")`, histogram-equalized grayscale detection, largest-face selection, clamped `padding_ratio` expansion, BGR→RGB conversion, `224×224` resize, `float32` `[0.0, 1.0]` normalization, and uniform video frame sampling up to `max_video_frames` with proper `cv2.VideoCapture.release()` in `finally`.
- [ ] **CREATE `src/data/prepare_dataset.py`**: Implement CLI (`python -m src.data.prepare_dataset --raw-dir data/raw --out-dir data/processed --config configs/training.yaml`) that scans `real/` and `fake/` images/videos, extracts face crops via `Preprocessor`, writes crops to `{train,val,test}/{real,fake}/` using `GroupShuffleSplit` keyed by `source_id`, and writes `manifest.csv` per Section 3.1.
- [ ] **CREATE `tests/test_preprocessor.py`**: Write unit tests (using synthetic OpenCV images, temporary `.avi` video files generated with `cv2.VideoWriter`, and monkeypatched `detect_face` where needed) covering largest-face selection, boundary-clamped padding, `224×224×3` float32 `[0, 1]` output, `NoFaceDetectedError`, `CorruptedMediaError`, uniform video sampling count, and zero `source_id` split leakage in `prepare_dataset.py`.

**Verification Gate:**
```powershell
uv run ruff check src tests
uv run pytest tests/test_config.py tests/test_preprocessor.py -v
```
*Pass criteria:* `ruff` reports 0 errors; all config and preprocessor tests pass with 0 warnings/failures.

---

### Phase 3: CNN, Vision Transformer & Hybrid Fusion Models `[Recommended Level: High]`
- [ ] **CREATE `src/models/cnn_branch.py`**: Implement `CNNModel` per Section 3.3: applies `keras.layers.Rescaling(255.0, name="cnn_rescale_255")` to `[0.0, 1.0]` input, invokes `keras.applications.EfficientNetB0(include_top=False, weights=self.weights, input_shape=(image_size, image_size, 3), pooling="avg")`, respects `freeze_backbone` via `backbone.trainable = not freeze_backbone`, and outputs a `(None, 1280)` local feature tensor.
- [ ] **CREATE `src/models/vit_branch.py`**: Implement Keras-serializable `@keras.saving.register_keras_serializable(package="deepfake")` layers `PatchEmbedding` (`Conv2D` patch projection + `Reshape` + learnable `Embedding` positional encodings with full `get_config`) and `TransformerEncoderBlock` (pre-norm `MultiHeadAttention` + residual + pre-norm 2-layer GELU MLP + residual with full `get_config`), plus `VisionTransformer.extract_features()` producing a `(None, embed_dim)` global feature tensor via `LayerNormalization` + `GlobalAveragePooling1D`.
- [ ] **CREATE `src/models/classifier.py`**: Implement `Classifier` factory and inference helpers per Section 3.3: `build_model("cnn" | "vit" | "hybrid", config)` (fusing parallel CNN + ViT outputs via `keras.layers.Concatenate` for `"hybrid"`, followed by `Dense(256, relu) -> Dropout(0.4) -> Dense(1, sigmoid)`), `load_model(path)` ensuring custom ViT layers are registered, `predict_probabilities(model, batch)`, and `classify_probability(prob, threshold)`.
- [ ] **CREATE `tests/test_models.py`**: Instantiate `"cnn"`, `"vit"`, and `"hybrid"` models with `cnn_weights=None` (fully offline), verify input `(2, 224, 224, 3)` → output `(2, 1)` probabilities in `[0.0, 1.0]`, verify `classify_probability` boundary cases (`< threshold`, `== threshold`, `> threshold`), and verify `.keras` save + `load_model` round-trip produces identical predictions (`np.allclose(..., atol=1e-5)`) for `"hybrid"` and `"vit"`.

**Verification Gate:**
```powershell
uv run ruff check src tests
uv run pytest tests/test_models.py -v
```
*Pass criteria:* `ruff` reports 0 errors; all 3 model variants build, run forward passes, and pass `.keras` save/reload numerical equivalence offline.

---

### Phase 4: Training, Evaluation & Comparison Pipeline `[Recommended Level: Medium]`
- [ ] **CREATE `src/data/dataset_loader.py`**: Implement `build_tf_dataset(split_dir: Path, image_size: int, batch_size: int, augment: bool, shuffle: bool, seed: int) -> tf.data.Dataset` using `keras.utils.image_dataset_from_directory` with explicit `class_names=["real", "fake"]` (enforcing `real=0, fake=1`), rescaling pixel values to `[0.0, 1.0]`, optional training-only light augmentation (`RandomFlip("horizontal")`, `RandomBrightness(0.1)`, `RandomContrast(0.1)`), and `.prefetch(tf.data.AUTOTUNE)`.
- [ ] **CREATE `src/training/train.py`**: Implement CLI (`python -m src.training.train --model {cnn,vit,hybrid} --data-dir data/processed --artifacts-dir artifacts --config configs/training.yaml` plus optional `--epochs` and `--no-pretrained` overrides for smoke testing). Configure `ModelCheckpoint` (saving best `val_loss` to `artifacts/models/{model}_best.keras`), `EarlyStopping`, and `ReduceLROnPlateau`; export history JSON (`artifacts/metrics/{model}_history.json`) and Matplotlib `Agg` accuracy/loss curves (`artifacts/plots/{model}_curves.png`).
- [ ] **CREATE `src/training/evaluate.py`**: Implement CLI (`python -m src.training.evaluate --data-dir data/processed/test --artifacts-dir artifacts --threshold 0.5`) that discovers available `{cnn,vit,hybrid}_best.keras` weights, evaluates each on the test split via `scikit-learn` (`accuracy_score`, `precision_score`, `recall_score`, `f1_score`, `confusion_matrix` with `labels=[0, 1]` and `zero_division=0`), saves per-model confusion matrix PNGs (`artifacts/plots/{model}_cm.png`), generates side-by-side comparison bar chart (`artifacts/plots/model_comparison.png`), and writes schema-validated `ComparisonReport` JSON to `artifacts/metrics/comparison.json`.
- [ ] **CREATE `tests/test_training_pipeline.py`**: Create a tiny synthetic processed dataset in `tmp_path` (`train`, `val`, `test` with `real/` and `fake/` 224×224 PNGs), run 1-epoch training for `"hybrid"` (with `cnn_weights=None`) and evaluation via Python entrypoints, and assert `.keras` model file, history JSON, curves PNG, confusion matrix PNG, comparison bar chart PNG, and valid `ComparisonReport` JSON are all generated cleanly.

**Verification Gate:**
```powershell
uv run ruff check src tests
uv run pytest tests/test_training_pipeline.py -v
```
*Pass criteria:* `ruff` reports 0 errors; 1-epoch synthetic train + evaluate pipeline completes cleanly and produces valid artifacts and `ComparisonReport` schema.

---

### Phase 5: FastAPI Backend & Inference Service `[Recommended Level: High]`
- [ ] **CREATE `src/api/validators.py`**: Implement `validate_and_save_upload(upload: UploadFile, settings: Settings)` as an async context manager yielding `(Path, Media)` that validates allowed extension, checks exact magic-byte signatures from Section 4, streams in 1 MB chunks enforcing `MAX_IMAGE_MB` / `MAX_VIDEO_MB` and non-empty checks, writes to a `uuid4` file in `TEMP_UPLOAD_DIR`, and unconditionally deletes the temp file in `finally`; also implement `validate_plot_filename(filename: str, plots_dir: Path) -> Path`.
- [ ] **CREATE `src/services/detector_service.py`**: Implement `DetectorService` managing model loading (`load()` catching missing/corrupt files to enter degraded state rather than crashing startup), `health()` returning `HealthResponse`, and `async predict(file_path: Path, media: Media) -> Prediction` using `asyncio.Semaphore(max_concurrent_inferences)` + `asyncio.to_thread(...)` to preprocess images/videos, run `Classifier.predict_probabilities`, compute mean `fake_probability` across face-detected frames, and assemble `Prediction` with `processing_time_ms`.
- [ ] **CREATE `src/api/routes.py`**: Implement `APIRouter` with `GET /api/health`, `POST /api/predict`, `GET /api/metrics` (validating `comparison.json` via `ComparisonReport`), and `GET /api/metrics/plots/{filename}` (`FileResponse` with `media_type="image/png"`), adhering strictly to the contracts and HTTP status codes in Section 3.4.
- [ ] **CREATE `src/api/main.py`**: Implement `create_app(settings: Settings | None = None) -> FastAPI` with `lifespan` loading `DetectorService` onto `app.state.detector`, centralized exception handlers converting `DeepFakeAppError` and unexpected exceptions into `ErrorResponse` JSON, optional `CORSMiddleware` from `CORS_ORIGINS`, static mount for `frontend/static` at `/static`, and `GET /` serving `frontend/index.html`, plus module-level `app` export guarded cleanly for `uvicorn src.api.main:app`.
- [ ] **CREATE `tests/test_api.py`**: Using FastAPI `TestClient`, test: (1) `GET /api/health` degraded mode + `POST /api/predict` returning `503` (`model_not_ready`) when weights missing; (2) `415` on bad extension or spoofed magic bytes (e.g., `.jpg` containing plain text); (3) `413` on oversized payload; (4) `400` on empty/corrupted file; (5) `422` on no-face image; (6) `200` valid `Prediction` for both image and video using a real saved tiny `.keras` test model in `tmp_path` + mocked face bbox; (7) temp upload directory is empty after both success and error requests; (8) `GET /api/metrics` `404` vs `200` and `GET /api/metrics/plots/..` path-traversal rejection (`400`/`404`).

**Verification Gate:**
```powershell
uv run ruff check src tests
uv run pytest tests/test_api.py -v
```
*Pass criteria:* `ruff` reports 0 errors; all API security, error-handling, degraded-mode, and inference tests pass; temp files are confirmed cleaned up.

---

### Phase 6: Frontend Web Interface, Documentation & E2E Smoke Tests `[Recommended Level: Medium]`
- [ ] **CREATE `frontend/index.html`**: Build semantic single-page HTML5 UI containing: title/subtitle ("DeepFake Detection — CNN + Vision Transformer"), model status banner (`#model-status-banner`), drag-and-drop / file-picker upload form (`#upload-form`, `#file-input`, `#drop-zone`, `#analyze-btn`), media preview container (`#preview-container`), loading indicator (`#loading-state`), inline error alert (`#error-alert`), prediction result card (`#result-card` with `#verdict-badge`, `#confidence-value`, `#confidence-bar`, `#fake-prob-value`, `#frames-summary`, `#latency-value`, and collapsible `#frame-breakdown-section` table), and Model Comparison panel (`#metrics-section` with `#metrics-table` and `#plots-gallery`).
- [ ] **CREATE `frontend/static/styles.css`**: Style all components with clean, responsive CSS variables, distinct high-contrast `REAL` (green) and `DEEPFAKE` (red) verdict badges, drag-over highlight states, animated loading spinner, responsive grid for comparison plots, and mobile breakpoints (`<= 640px`).
- [ ] **CREATE `frontend/static/app.js`**: Implement vanilla ES6 frontend logic: fetch `/api/health` on load (toggle degraded warning & button state), fetch `/api/metrics` on load (populate comparison table + plot `<img>` cards or empty-state message), handle drag-and-drop & file-picker selection with client-side extension/size checks and `URL.createObjectURL` preview cleanup, submit `FormData` to `POST /api/predict`, render image/video results and per-frame table safely using DOM text nodes (no unsafe `innerHTML` with untrusted filenames), and display friendly error messages for `413`, `415`, `422`, `503`, and network errors.
- [ ] **CREATE `README.md`**: Document Windows PowerShell setup (`uv sync --dev`, `Copy-Item .env.example .env`), raw dataset folder structure (`data/raw/real`, `data/raw/fake`), preprocessing/training/evaluation CLI commands (including Colab/Kaggle GPU training guidance), local server launch (`uv run uvicorn src.api.main:app --host 127.0.0.1 --port 8000`), and API endpoint summary.
- [ ] **CREATE `tests/test_e2e_smoke.py`**: Verify via `TestClient` that `GET /` returns `200` `text/html` containing all required DOM IDs (`#upload-form`, `#file-input`, `#result-card`, `#metrics-section`), `GET /static/styles.css` and `GET /static/app.js` return `200` with non-empty bodies, and a full end-to-end flow (`create_app` → `/api/health` → `/api/predict` → `/api/metrics`) succeeds cleanly.

**Verification Gate:**
```powershell
uv run ruff check src tests
uv run pytest -v
uv run python -c "import os; from fastapi.testclient import TestClient; os.environ.setdefault('APP_ENV','test'); os.environ.setdefault('APP_HOST','127.0.0.1'); os.environ.setdefault('APP_PORT','8000'); os.environ.setdefault('LOG_LEVEL','INFO'); os.environ.setdefault('MODEL_PATH','artifacts/models/hybrid_best.keras'); os.environ.setdefault('DECISION_THRESHOLD','0.5'); os.environ.setdefault('MAX_CONCURRENT_INFERENCES','2'); os.environ.setdefault('MAX_IMAGE_MB','10'); os.environ.setdefault('MAX_VIDEO_MB','50'); os.environ.setdefault('MAX_VIDEO_FRAMES','16'); os.environ.setdefault('FACE_PADDING_RATIO','0.2'); os.environ.setdefault('MIN_FACE_SIZE_PX','30'); os.environ.setdefault('METRICS_PATH','artifacts/metrics/comparison.json'); os.environ.setdefault('PLOTS_DIR','artifacts/plots'); from src.api.main import create_app; c = TestClient(create_app()); assert c.get('/').status_code == 200; assert c.get('/api/health').status_code == 200; print('E2E_SMOKE_OK')"
```
*Pass criteria:* `ruff` reports 0 errors across entire repo; full `pytest -v` suite passes 100%; smoke script exits `0` printing `E2E_SMOKE_OK` without hanging.

---

## 6. Deviations & Known Risks Log

| Phase | File | Planned | Actual / Reason |
| :--- | :--- | :--- | :--- |
| 1 | `.env.example` | `CORS_ORIGINS=[http://127.0.0.1:8000](http://127.0.0.1:8000),http://localhost:8000` (markdown link artifact in Section 1) | Written as plain `CORS_ORIGINS=http://127.0.0.1:8000,http://localhost:8000` (approved cleanup). |
