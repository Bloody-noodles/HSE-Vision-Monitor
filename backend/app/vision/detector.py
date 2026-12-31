"""Lazy Ultralytics YOLO11n adapter; no safety interpretation lives here."""

from pathlib import Path
from collections.abc import Mapping, Sequence
import os
import time
from typing import List

from .preprocessing import preprocess_frame, validate_frame
from .schemas import CLASS_NAMES, Detection


class DetectorError(RuntimeError):
    """Base class for detector setup and inference failures."""


def _as_list(value) -> list:
    """Convert common torch/NumPy result containers to Python lists."""
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "tolist"):
        value = value.tolist()
    return value


def _normalize_class_name(name: object) -> str:
    if not isinstance(name, str) or not name.strip():
        raise DetectorError("checkpoint class names must be non-empty strings")
    return "_".join(name.strip().casefold().replace("-", " ").split())


def checkpoint_class_id_map(model_names: object) -> dict[int, int]:
    """Validate checkpoint names and map raw model IDs to canonical app IDs."""
    if isinstance(model_names, Mapping):
        if any(isinstance(index, bool) or not isinstance(index, int) for index in model_names):
            raise DetectorError("checkpoint class IDs must be integers")
        names_by_id = dict(model_names)
    elif isinstance(model_names, Sequence) and not isinstance(model_names, (str, bytes)):
        names_by_id = dict(enumerate(model_names))
    else:
        raise DetectorError("checkpoint must expose class names as an ID mapping or ordered sequence")

    expected_ids = set(range(len(CLASS_NAMES)))
    if set(names_by_id) != expected_ids:
        raise DetectorError(
            f"checkpoint class IDs must be exactly {sorted(expected_ids)}; got {sorted(names_by_id)}"
        )

    canonical_ids = {name: index for index, name in enumerate(CLASS_NAMES)}
    mapped: dict[int, int] = {}
    seen_names: set[str] = set()
    for raw_id, raw_name in names_by_id.items():
        name = _normalize_class_name(raw_name)
        if name not in canonical_ids:
            raise DetectorError(f"unknown checkpoint class name {raw_name!r}")
        if name in seen_names:
            raise DetectorError(f"duplicate checkpoint class name {raw_name!r}")
        seen_names.add(name)
        mapped[raw_id] = canonical_ids[name]

    if seen_names != set(CLASS_NAMES) or len(mapped) != len(CLASS_NAMES):
        missing = sorted(set(CLASS_NAMES) - seen_names)
        raise DetectorError(f"checkpoint class mapping is incomplete; missing {missing}")
    return mapped


def detections_from_result(result, transform, class_id_map: Mapping[int, int]) -> List[Detection]:
    """Normalize one Ultralytics Results object into original-frame boxes."""
    boxes = getattr(result, "boxes", None)
    if boxes is None:
        return []
    xyxy = _as_list(boxes.xyxy)
    classes = _as_list(boxes.cls)
    confidences = _as_list(boxes.conf)
    if not (len(xyxy) == len(classes) == len(confidences)):
        raise DetectorError("model returned mismatched box, class, and confidence counts")

    detections = []
    for box, class_id, confidence in zip(xyxy, classes, confidences):
        raw_class_id = int(class_id)
        if raw_class_id not in class_id_map:
            raise DetectorError(f"model returned unmapped checkpoint class id {raw_class_id}")
        class_id = class_id_map[raw_class_id]
        source_box = transform.to_source_xyxy(tuple(float(value) for value in box))
        # Boxes entirely in letterbox padding are not detections in the source image.
        if source_box[2] <= source_box[0] or source_box[3] <= source_box[1]:
            continue
        detections.append(
            Detection(
                class_id=class_id,
                class_name=CLASS_NAMES[class_id],
                confidence=float(confidence),
                bbox_xyxy=source_box,
            )
        )
    return detections


class YoloDetector:
    """Run the existing local YOLO11n checkpoint on CPU by default."""

    def __init__(
        self,
        model_path: str | Path | None = None,
        image_size: int = 416,
        confidence: float = 0.25,
        device: str = "cpu",
        model=None,
    ) -> None:
        self.model_path = Path(model_path) if model_path is not None else Path(__file__).resolve().parents[3] / "best.pt"
        if image_size <= 0:
            raise ValueError("image_size must be positive")
        if not 0.0 <= confidence <= 1.0:
            raise ValueError("confidence must be between 0 and 1")
        self.image_size = image_size
        self.confidence = confidence
        self.device = device
        if model is not None:
            self.model = model
            self.class_id_map = checkpoint_class_id_map(getattr(self.model, "names", None))
            return
        if not self.model_path.is_file():
            raise FileNotFoundError(f"local model checkpoint not found: {self.model_path}")
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise DetectorError("Ultralytics is required to load YOLO11n") from exc
        try:
            self.model = YOLO(str(self.model_path))
        except Exception as exc:
            raise DetectorError(f"failed to load local checkpoint {self.model_path}") from exc
        try:
            self.class_id_map = checkpoint_class_id_map(self.model.names)
        except DetectorError as exc:
            raise DetectorError(f"invalid class mapping in local checkpoint {self.model_path}: {exc}") from exc

    def detect(self, frame, *, profile: dict | None = None) -> List[Detection]:
        """Return detections in source-frame pixel coordinates, with no tracking."""
        started_ns = time.perf_counter_ns() if profile is not None else 0
        info = validate_frame(frame)
        model_frame, transform = preprocess_frame(frame, target_size=self.image_size)
        if profile is not None:
            profile["detector_preprocess_ms"] = (time.perf_counter_ns() - started_ns) / 1_000_000
            predict_started_ns = time.perf_counter_ns()
        try:
            results = self.model.predict(
                source=model_frame,
                imgsz=self.image_size,
                conf=self.confidence,
                device=self.device,
                verbose=False,
            )
        except Exception as exc:
            raise DetectorError("YOLO inference failed") from exc
        if profile is not None:
            profile["ultralytics_predict_total_ms"] = (time.perf_counter_ns() - predict_started_ns) / 1_000_000
        if not results:
            return []
        if profile is not None:
            speed = getattr(results[0], "speed", None) or {}
            for stage in ("preprocess", "inference", "postprocess"):
                if stage in speed:
                    profile[f"ultralytics_{stage}_ms"] = float(speed[stage])
            mapping_started_ns = time.perf_counter_ns()
        detections = detections_from_result(results[0], transform, self.class_id_map)
        # Guard the model adapter's coordinate contract against malformed output.
        for detection in detections:
            x1, y1, x2, y2 = detection.bbox_xyxy
            if x2 > info.width or y2 > info.height:
                raise DetectorError("model output box lies outside the source frame")
        if profile is not None:
            profile["detection_mapping_ms"] = (time.perf_counter_ns() - mapping_started_ns) / 1_000_000
        return detections

    def warmup(self) -> int | None:
        """Initialize the predictor before camera frames and honor configured CPU threads.

        Ultralytics selects its CPU device on the first prediction and resets
        PyTorch's intra-op thread count. Run that one-time setup during startup,
        then reapply the existing OMP thread setting so subsequent frames use
        the deployment's configured CPU budget.
        """
        import numpy as np

        self.detect(np.zeros((self.image_size, self.image_size, 3), dtype=np.uint8))
        if self.device.casefold() != "cpu":
            return None

        try:
            configured_threads = int(os.environ.get("OMP_NUM_THREADS", ""))
        except ValueError:
            configured_threads = 0
        if configured_threads > 0:
            import torch

            torch.set_num_threads(configured_threads)
            return torch.get_num_threads()

        try:
            import torch
        except ImportError:
            return None
        return torch.get_num_threads()
