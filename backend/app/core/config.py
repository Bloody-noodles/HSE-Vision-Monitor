"""Small environment-backed configuration for the local backend."""

from dataclasses import dataclass
import os
from pathlib import Path

from backend.app.safety.association import PPE_CLASS_NAMES


PROJECT_ROOT = Path(__file__).resolve().parents[3]


def _parse_required_ppe(raw: str) -> frozenset[str]:
    values = frozenset(value.strip() for value in raw.split(",") if value.strip())
    invalid = values - set(PPE_CLASS_NAMES)
    if invalid:
        raise ValueError(f"HSE_REQUIRED_PPE contains unsupported classes: {sorted(invalid)}")
    return values


@dataclass(frozen=True, slots=True)
class AppConfig:
    database_path: Path = PROJECT_ROOT / "data" / "hse_incidents.sqlite3"
    oversized_person_diagnostic_dir: Path | None = None
    camera_id: str = "camera-01"
    required_ppe: frozenset[str] = frozenset()
    enable_inference: bool = False
    model_path: Path = PROJECT_ROOT / "best.pt"
    inference_image_size: int = 416
    websocket_queue_size: int = 16
    max_websocket_message_bytes: int = 65536

    def __post_init__(self) -> None:
        if not self.camera_id.strip():
            raise ValueError("camera_id must not be empty")
        if self.websocket_queue_size < 1 or self.max_websocket_message_bytes < 128:
            raise ValueError("WebSocket queue and message limits must be positive")
        if self.inference_image_size < 32:
            raise ValueError("inference_image_size must be at least 32 pixels")
        invalid = self.required_ppe - set(PPE_CLASS_NAMES)
        if invalid:
            raise ValueError(f"required_ppe contains unsupported classes: {sorted(invalid)}")
        data_root = self.database_path.parent.resolve()
        diagnostic_dir = self.oversized_person_diagnostic_dir
        if diagnostic_dir is None:
            diagnostic_dir = data_root / "model_diagnostics" / "oversized_person"
        else:
            diagnostic_dir = Path(diagnostic_dir)
            if not diagnostic_dir.is_absolute():
                diagnostic_dir = data_root / diagnostic_dir
            diagnostic_dir = diagnostic_dir.resolve()
        if diagnostic_dir != data_root and data_root not in diagnostic_dir.parents:
            raise ValueError("oversized_person_diagnostic_dir must be under the data directory")
        object.__setattr__(self, "oversized_person_diagnostic_dir", diagnostic_dir)

    @classmethod
    def from_environment(cls) -> "AppConfig":
        database = Path(os.environ.get("HSE_DATABASE_PATH", str(PROJECT_ROOT / "data" / "hse_incidents.sqlite3")))
        diagnostic_dir = os.environ.get("HSE_OVERSIZED_PERSON_DIAGNOSTIC_DIR")
        return cls(
            database_path=database,
            oversized_person_diagnostic_dir=Path(diagnostic_dir) if diagnostic_dir else None,
            camera_id=os.environ.get("HSE_CAMERA_ID", "camera-01"),
            required_ppe=_parse_required_ppe(os.environ.get("HSE_REQUIRED_PPE", "")),
            enable_inference=os.environ.get("HSE_ENABLE_INFERENCE", "0").strip().lower() in {"1", "true", "yes"},
            model_path=Path(os.environ.get("HSE_MODEL_PATH", str(PROJECT_ROOT / "best.pt"))),
            inference_image_size=int(os.environ.get("HSE_INFERENCE_IMAGE_SIZE", "416")),
        )
