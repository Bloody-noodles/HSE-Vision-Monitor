"""Normalized polygon zones and bottom-centre person-anchor evaluation."""

from dataclasses import dataclass
import math
from typing import Sequence, Tuple

from backend.app.vision.schemas import Detection


Point = Tuple[float, float]


@dataclass(frozen=True, slots=True)
class SafetyZone:
    zone_id: str
    name: str
    polygon: Tuple[Point, ...]
    enabled: bool = True
    severity: str = "red"
    description: str = ""

    def __post_init__(self) -> None:
        if not self.zone_id.strip() or not self.name.strip():
            raise ValueError("zone_id and name must not be empty")
        if len(self.polygon) < 3:
            raise ValueError("zone polygon requires at least three points")
        for point in self.polygon:
            if len(point) != 2 or any(
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or not 0.0 <= value <= 1.0
                for value in point
            ):
                raise ValueError("zone coordinates must be finite normalized (x, y) points in [0, 1]")
        if self.severity not in {"amber", "red"}:
            raise ValueError("zone severity must be 'amber' or 'red'")


@dataclass(frozen=True, slots=True)
class ZoneObservation:
    track_id: int | None
    zone_id: str
    zone_name: str
    inside: bool | None
    person_detection: Detection
    severity: str


def point_in_polygon(point: Point, polygon: Sequence[Point]) -> bool:
    """Return true for points inside or on the boundary of a polygon."""
    x, y = point
    inside = False
    for index, (x1, y1) in enumerate(polygon):
        x2, y2 = polygon[(index + 1) % len(polygon)]
        cross = (x - x1) * (y2 - y1) - (y - y1) * (x2 - x1)
        if abs(cross) <= 1e-12 and min(x1, x2) - 1e-12 <= x <= max(x1, x2) + 1e-12 and min(y1, y2) - 1e-12 <= y <= max(y1, y2) + 1e-12:
            return True
        if (y1 > y) != (y2 > y):
            crossing_x = x1 + (y - y1) * (x2 - x1) / (y2 - y1)
            if x < crossing_x:
                inside = not inside
    return inside


class RestrictedZoneEngine:
    def __init__(self, zones: Sequence[SafetyZone] = (), min_person_confidence: float = 0.25) -> None:
        if not 0.0 <= min_person_confidence <= 1.0:
            raise ValueError("min_person_confidence must be between 0 and 1")
        self.zones = tuple(zones)
        self.min_person_confidence = min_person_confidence
        ids = [zone.zone_id for zone in self.zones]
        if len(set(ids)) != len(ids):
            raise ValueError("zone IDs must be unique")

    def observe(
        self,
        people: Sequence[Detection],
        frame_shape: Tuple[int, int],
    ) -> Tuple[ZoneObservation, ...]:
        height, width = frame_shape
        if height <= 0 or width <= 0:
            raise ValueError("frame_shape must be positive (height, width)")
        observations = []
        for person in people:
            if person.class_id != 0:
                continue
            x1, y1, x2, y2 = person.bbox_xyxy
            valid_box = x1 >= 0 and y1 >= 0 and x2 <= width and y2 <= height
            anchor = ((x1 + x2) / (2.0 * width), y2 / height)
            for zone in self.zones:
                if zone.enabled:
                    inside = (
                        point_in_polygon(anchor, zone.polygon)
                        if valid_box
                        and person.track_id is not None
                        and person.confidence >= self.min_person_confidence
                        else None
                    )
                    observations.append(
                        ZoneObservation(person.track_id, zone.zone_id, zone.name, inside, person, zone.severity)
                    )
        return tuple(observations)
