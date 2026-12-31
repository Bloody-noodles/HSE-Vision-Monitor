"""ByteTrack adapter with session-scoped IDs; independent from PPE rules."""

from dataclasses import dataclass
from typing import Protocol, Sequence, Tuple

from .schemas import Detection


class TrackerError(RuntimeError):
    pass


@dataclass(frozen=True, slots=True)
class ByteTrackConfig:
    track_high_thresh: float = 0.25
    track_low_thresh: float = 0.10
    new_track_thresh: float = 0.25
    track_buffer: int = 30
    match_thresh: float = 0.80
    fuse_score: bool = True
    frame_rate: int = 30

    def __post_init__(self) -> None:
        if not 0.0 <= self.track_low_thresh <= self.track_high_thresh <= 1.0:
            raise ValueError("tracking thresholds must satisfy 0 <= low <= high <= 1")
        if not 0.0 <= self.new_track_thresh <= 1.0 or not 0.0 <= self.match_thresh <= 1.0:
            raise ValueError("new-track and match thresholds must be between 0 and 1")
        if self.track_buffer < 1 or self.frame_rate < 1:
            raise ValueError("track_buffer and frame_rate must be positive")


@dataclass(frozen=True, slots=True)
class TrackAssignment:
    detection_index: int
    track_id: int


class TrackerBackend(Protocol):
    def update(self, detections: Sequence[Detection], frame_shape: Tuple[int, int]) -> Sequence[TrackAssignment]: ...
    def reset(self) -> None: ...


class _UltralyticsByteTrackBackend:
    """Thin adapter for the BYTETracker API in the installed Ultralytics package."""

    def __init__(self, config: ByteTrackConfig) -> None:
        try:
            import torch
            from ultralytics.engine.results import Boxes
            from ultralytics.trackers.byte_tracker import BYTETracker
            from ultralytics.utils import IterableSimpleNamespace
        except ImportError as exc:
            raise TrackerError("PyTorch and Ultralytics are required for ByteTrack") from exc
        self._torch = torch
        self._boxes_type = Boxes
        args = IterableSimpleNamespace(
            track_high_thresh=config.track_high_thresh,
            track_low_thresh=config.track_low_thresh,
            new_track_thresh=config.new_track_thresh,
            track_buffer=config.track_buffer,
            match_thresh=config.match_thresh,
            fuse_score=config.fuse_score,
        )
        self._tracker = BYTETracker(args, frame_rate=config.frame_rate)

    def update(self, detections: Sequence[Detection], frame_shape: Tuple[int, int]) -> Sequence[TrackAssignment]:
        height, width = frame_shape
        rows = [
            [*detection.bbox_xyxy, detection.confidence, detection.class_id]
            for detection in detections
        ]
        tensor = self._torch.tensor(rows, dtype=self._torch.float32).reshape(-1, 6)
        boxes = self._boxes_type(tensor, orig_shape=(height, width))
        tracks = self._tracker.update(boxes)
        assignments = []
        for track in tracks:
            if len(track) < 8:
                raise TrackerError("installed ByteTrack returned an unsupported track row")
            detection_index = int(track[7])
            track_id = int(track[4])
            assignments.append(TrackAssignment(detection_index, track_id))
        return assignments

    def reset(self) -> None:
        self._tracker.reset()


class ByteTrackAdapter:
    """Add temporary IDs to detections through Ultralytics' ByteTrack engine.

    Construct with `from_ultralytics()` for the concrete backend, or inject a
    small backend in tests. Call reset when a camera/session stops; IDs are not
    identities and must not be retained across sessions.
    """

    def __init__(self, backend: TrackerBackend) -> None:
        self._backend = backend

    @classmethod
    def from_ultralytics(cls, config: ByteTrackConfig | None = None) -> "ByteTrackAdapter":
        return cls(_UltralyticsByteTrackBackend(config or ByteTrackConfig()))

    def update(self, detections: Sequence[Detection], frame_shape: Tuple[int, int]) -> list[Detection]:
        height, width = frame_shape
        if height <= 0 or width <= 0:
            raise ValueError("frame_shape must be positive (height, width)")
        for detection in detections:
            x1, y1, x2, y2 = detection.bbox_xyxy
            if x1 < 0 or y1 < 0 or x2 > width or y2 > height:
                raise ValueError("detection box lies outside the frame")

        # M4 tracks people only; PPE boxes remain untracked for later M5
        # person-to-PPE association. Still update with an empty list each frame
        # so ByteTrack can age lost person tracks correctly.
        person_indices = [i for i, detection in enumerate(detections) if detection.class_id == 0]
        person_detections = [detections[i] for i in person_indices]
        assignments = self._backend.update(person_detections, frame_shape)
        assigned: dict[int, int] = {}
        used_ids = set()
        for assignment in assignments:
            person_index, track_id = assignment.detection_index, assignment.track_id
            if isinstance(person_index, bool) or not isinstance(person_index, int) or not 0 <= person_index < len(person_detections):
                raise TrackerError("tracker returned an invalid detection index")
            if isinstance(track_id, bool) or not isinstance(track_id, int) or track_id < 1:
                raise TrackerError("tracker returned an invalid temporary track ID")
            original_index = person_indices[person_index]
            if original_index in assigned or track_id in used_ids:
                raise TrackerError("tracker returned duplicate detection or track assignments")
            assigned[original_index] = track_id
            used_ids.add(track_id)
        return [detection.with_track_id(assigned.get(i)) for i, detection in enumerate(detections)]

    def reset(self) -> None:
        self._backend.reset()
