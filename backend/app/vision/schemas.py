"""Stable model-independent vision records.

Coordinates are xyxy pixels in the original submitted frame, with origin at
the top-left. This module intentionally has no NumPy/Ultralytics dependency.
"""

from dataclasses import dataclass, replace
import math
from typing import Optional, Tuple


CLASS_NAMES = (
    "person",
    "helmet",
    "safety_vest",
    "goggles",
    "gloves",
    "boots",
    "mask",
)


@dataclass(frozen=True, slots=True)
class Detection:
    class_id: int
    class_name: str
    confidence: float
    bbox_xyxy: Tuple[float, float, float, float]
    track_id: Optional[int] = None

    def __post_init__(self) -> None:
        if isinstance(self.class_id, bool) or not isinstance(self.class_id, int):
            raise TypeError("class_id must be an integer")
        if not 0 <= self.class_id < len(CLASS_NAMES):
            raise ValueError(f"class_id must be between 0 and {len(CLASS_NAMES) - 1}")
        if self.class_name != CLASS_NAMES[self.class_id]:
            raise ValueError("class_name does not match the fixed model class mapping")
        if isinstance(self.confidence, bool) or not isinstance(self.confidence, (int, float)):
            raise TypeError("confidence must be a number")
        if not math.isfinite(self.confidence) or not 0.0 <= self.confidence <= 1.0:
            raise ValueError("confidence must be finite and between 0 and 1")
        if len(self.bbox_xyxy) != 4:
            raise ValueError("bbox_xyxy must contain four coordinates")
        if any(isinstance(value, bool) or not isinstance(value, (int, float)) for value in self.bbox_xyxy):
            raise TypeError("bbox_xyxy coordinates must be numbers")
        if not all(math.isfinite(value) for value in self.bbox_xyxy):
            raise ValueError("bbox_xyxy coordinates must be finite")
        x1, y1, x2, y2 = self.bbox_xyxy
        if x2 <= x1 or y2 <= y1:
            raise ValueError("bbox_xyxy must have positive width and height")
        if self.track_id is not None and (
            isinstance(self.track_id, bool)
            or not isinstance(self.track_id, int)
            or self.track_id < 1
        ):
            raise ValueError("track_id must be a positive integer or None")

    def with_track_id(self, track_id: Optional[int]) -> "Detection":
        return replace(self, track_id=track_id)

    def to_dict(self) -> dict:
        return {
            "class_id": self.class_id,
            "class_name": self.class_name,
            "confidence": float(self.confidence),
            "bbox_xyxy": [float(value) for value in self.bbox_xyxy],
            "track_id": self.track_id,
        }
