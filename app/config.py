"""Typed application configuration for EchoSight loaded from YAML and env vars."""

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


PROJECT_ROOT = Path(__file__).resolve().parent.parent


class CameraConfig(BaseModel):
    index: int = 0
    video_source: Optional[str] = None
    capture_width: int = 1280
    capture_height: int = 720
    process_width: int = 480
    process_height: int = 360


class DetectorConfig(BaseModel):
    model_path: str = "models/yolo26n.onnx"
    device: str = "auto"  # "auto", "cuda", "cpu"
    imgsz: int = 416
    default_confidence: float = 0.45
    frame_skip: int = 1  # 1 = infer every frame; >1 skips intermediate frames
    class_confidence: Dict[str, float] = Field(
        default_factory=lambda: {
            "person": 0.58,
            "car": 0.50,
            "bus": 0.50,
            "truck": 0.50,
            "motorcycle": 0.50,
            "bicycle": 0.48,
            "chair": 0.45,
            "bottle": 0.45,
            "dog": 0.48,
            "stairs": 0.40,
            "pothole": 0.40,
            "speed_breaker": 0.40,
            "auto_rickshaw": 0.45,
            "cow": 0.45,
            "pole": 0.40,
        }
    )
    min_box_area_ratio: float = 0.008
    min_box_width_px: int = 16
    min_box_height_px: int = 20
    # (min_aspect_h_over_w, max_aspect_h_over_w) to suppress hands/books detected as person
    aspect_ratio_limits: Dict[str, Tuple[float, float]] = Field(
        default_factory=lambda: {
            "person": (0.85, 5.0),
            "pole": (1.5, 15.0),
        }
    )
    # Require an object to appear in N consecutive frames before announcing
    confirmation_frames: int = 2
    confirmation_iou_threshold: float = 0.25


class FusionConfig(BaseModel):
    left_boundary_ratio: float = 0.35
    right_boundary_ratio: float = 0.65


class DepthConfig(BaseModel):
    focal_length_px: float = 360.0
    very_close_m: float = 1.5
    near_m: float = 3.5
    walking_speed_mps: float = 1.3
    reaction_time_sec: float = 1.2
    system_latency_sec: float = 0.8
    approaching_lead_m: float = 0.7
    use_latency_aware_thresholds: bool = True
    smoothing_window: int = 5
    # Typical physical height (metres) used for pinhole distance estimation
    known_heights_m: Dict[str, float] = Field(
        default_factory=lambda: {
            "person": 1.65,
            "car": 1.50,
            "bus": 3.00,
            "truck": 2.80,
            "motorcycle": 1.15,
            "bicycle": 1.05,
            "auto_rickshaw": 1.75,
            "chair": 0.85,
            "dining table": 0.75,
            "table": 0.75,
            "bottle": 0.25,
            "dog": 0.55,
            "cow": 1.35,
            "pole": 2.50,
            "stairs": 1.20,
            "pothole": 0.30,
            "speed_breaker": 0.20,
            "door": 2.00,
            "bag": 0.45,
            "backpack": 0.45,
        }
    )
    default_height_m: float = 1.0


class TrackerConfig(BaseModel):
    iou_threshold: float = 0.25
    max_misses: int = 4
    history_length: int = 6
    approaching_growth_threshold: float = 1.12


class DecisionConfig(BaseModel):
    global_cooldown_sec: float = 2.0
    per_object_cooldown_sec: float = 8.0
    emergency_cooldown_sec: float = 1.2
    approaching_multiplier: float = 1.5
    default_hazard_weight: float = 1.5
    hazard_weights: Dict[str, float] = Field(
        default_factory=lambda: {
            "car": 4.0,
            "bus": 4.0,
            "truck": 4.0,
            "motorcycle": 3.5,
            "auto_rickshaw": 3.5,
            "bicycle": 3.0,
            "stairs": 3.8,
            "pothole": 3.6,
            "speed_breaker": 3.0,
            "open_drain": 3.8,
            "pole": 2.8,
            "cow": 3.0,
            "person": 2.5,
            "dog": 2.2,
            "chair": 2.0,
            "table": 2.0,
            "dining table": 2.0,
            "barricade": 3.2,
            "bottle": 0.8,
            "cup": 0.7,
            "book": 0.5,
        }
    )
    closeness_weights: Dict[str, float] = Field(
        default_factory=lambda: {
            "very close": 3.0,
            "near": 1.5,
            "close": 1.5,
            "far": 0.4,
        }
    )
    position_weights: Dict[str, float] = Field(
        default_factory=lambda: {
            "ahead": 2.0,
            "left": 1.0,
            "right": 1.0,
        }
    )


class OCRConfig(BaseModel):
    pause_seconds: float = 4.0
    tesseract_cmd: Optional[str] = None
    psm: int = 6
    oem: int = 3
    upscale_min_width: int = 800


class AudioConfig(BaseModel):
    default_language: str = "en-IN"
    supported_languages: List[str] = Field(
        default_factory=lambda: ["en-IN", "hi-IN", "bn-IN", "ta-IN"]
    )
    sarvam_model: str = "bulbul:v3"
    sarvam_speaker: str = "anushka"
    sarvam_output_codec: str = "wav"
    sarvam_pace: float = 1.05
    audio_cache_dir: str = "audio/cache"
    daily_sarvam_tts_cap: int = 250
    enable_pyttsx3_fallback: bool = True
    pyttsx3_rate: int = 175


class ServerConfig(BaseModel):
    host: str = "0.0.0.0"
    port: int = 8000
    max_fps: int = 10
    jpeg_quality: int = 75
    max_upload_bytes: int = 2_097_152  # 2 MB limit for /api/ocr & /api/describe
    rate_limit_requests_per_min: int = 60
    public_demo_cache_only: bool = False


class EchoSightSettings(BaseSettings):
    """Top-level EchoSight configuration."""

    model_config = SettingsConfigDict(
        env_prefix="ECHOSIGHT_",
        env_nested_delimiter="__",
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    log_level: str = "INFO"
    sarvam_api_key: Optional[str] = Field(default=None, alias="SARVAM_API_KEY")

    camera: CameraConfig = Field(default_factory=CameraConfig)
    detector: DetectorConfig = Field(default_factory=DetectorConfig)
    fusion: FusionConfig = Field(default_factory=FusionConfig)
    depth: DepthConfig = Field(default_factory=DepthConfig)
    tracker: TrackerConfig = Field(default_factory=TrackerConfig)
    decision: DecisionConfig = Field(default_factory=DecisionConfig)
    ocr: OCRConfig = Field(default_factory=OCRConfig)
    audio: AudioConfig = Field(default_factory=AudioConfig)
    server: ServerConfig = Field(default_factory=ServerConfig)


def load_settings(config_path: Optional[Path] = None) -> EchoSightSettings:
    """Load settings from config.yaml (if present) and environment overrides."""
    load_dotenv(PROJECT_ROOT / ".env", override=False)
    path = config_path or (PROJECT_ROOT / "config.yaml")
    yaml_data = {}
    if path.exists():
        with path.open("r", encoding="utf-8") as fh:
            loaded = yaml.safe_load(fh)
            if isinstance(loaded, dict):
                yaml_data = loaded

    # Allow SARVAM_API_KEY without prefix as well as ECHOSIGHT_SARVAM_API_KEY
    import os

    if "sarvam_api_key" not in yaml_data and os.environ.get("SARVAM_API_KEY"):
        yaml_data["sarvam_api_key"] = os.environ["SARVAM_API_KEY"]

    return EchoSightSettings(**yaml_data)
