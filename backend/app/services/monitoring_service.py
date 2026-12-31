"""M4/M5 integration boundary; camera/model acquisition stays external."""

import asyncio
import json
import logging
from pathlib import Path
import sys
import time
from dataclasses import asdict, dataclass, replace
from datetime import datetime
from typing import Iterable, Mapping, Sequence
from uuid import uuid4

from backend.app.database.repository import SQLiteRepository
from backend.app.safety.engine import PPERequirements, SafetyEngine, SafetyEvent, TemporalConfig
from backend.app.safety.zones import SafetyZone
from backend.app.safety.visibility import assess_helmet_visibility, assess_ppe_visibility
from backend.app.vision.schemas import Detection
from backend.app.vision.preprocessing import validate_frame
from backend.app.websocket.hub import EventHub

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)
logger.propagate = False
if not any(getattr(handler, "_hse_diagnostic_handler", False) for handler in logger.handlers):
    diagnostic_handler = logging.StreamHandler(sys.stderr)
    diagnostic_handler.setLevel(logging.INFO)
    diagnostic_handler.setFormatter(logging.Formatter("%(levelname)s %(name)s: %(message)s"))
    diagnostic_handler._hse_diagnostic_handler = True
    logger.addHandler(diagnostic_handler)


def _detection_summary(detection: Detection) -> dict:
    return detection.to_dict()


@dataclass(frozen=True, slots=True)
class CameraSessionState:
    session_id: str | None = None
    running: bool = False
    source: str = "browser"
    camera_connected: bool = False


class MonitoringService:
    """Accept tracked detections, evaluate M5, persist transitions, and publish.

    M7's browser capture and the optional detector lifecycle will feed this
    interface. No camera, model, or heavyweight runtime is constructed here.
    """

    def __init__(
        self,
        repository: SQLiteRepository,
        event_hub: EventHub,
        camera_id: str,
        required_ppe: Iterable[str] = (),
        zones: Sequence[SafetyZone] = (),
        temporal_config: TemporalConfig | None = None,
        detector=None,
        tracker=None,
        oversized_person_diagnostic_dir: Path | None = None,
    ) -> None:
        self.repository = repository
        self.event_hub = event_hub
        self.camera_id = camera_id
        self.required_ppe = frozenset(required_ppe)
        self.zones = tuple(zones)
        self.temporal_config = temporal_config or TemporalConfig()
        self.safety_engine = self._new_safety_engine()
        self.detector = detector
        self.tracker = tracker
        self.oversized_person_diagnostic_dir = Path(oversized_person_diagnostic_dir or repository.database_path.parent / "model_diagnostics" / "oversized_person")
        self._oversized_person_capture_session_id: str | None = None
        self.session = CameraSessionState()
        self._process_lock = asyncio.Lock()
        self._capture_attached = False
        self._last_frame_sequence = 0
        self._last_helmet_diagnostic_log: dict[int, tuple[str, float]] = {}

    def _new_safety_engine(self) -> SafetyEngine:
        return SafetyEngine(PPERequirements(default_required=self.required_ppe), temporal_config=self.temporal_config, zones=self.zones)

    def set_requirements(self, required_ppe: Iterable[str]) -> None:
        if self.session.running:
            raise RuntimeError("stop monitoring before changing PPE requirements")
        self.required_ppe = frozenset(required_ppe)
        self.safety_engine = self._new_safety_engine()

    def set_zones(self, zones: Sequence[SafetyZone]) -> None:
        if self.session.running:
            raise RuntimeError("stop monitoring before changing zones")
        self.zones = tuple(zones)
        self.safety_engine = self._new_safety_engine()

    @property
    def inference_configured(self) -> bool:
        return self.detector is not None and self.tracker is not None

    def set_vision_pipeline(self, detector, tracker) -> None:
        """Inject an already configured M4 detector and tracker explicitly."""
        if self.session.running:
            raise RuntimeError("stop monitoring before changing the vision pipeline")
        self.detector = detector
        self.tracker = tracker

    async def start(self, source: str = "browser") -> CameraSessionState:
        async with self._process_lock:
            if self.session.running:
                return self.session
            self.safety_engine.reset()
            if self.tracker is not None:
                await asyncio.to_thread(self.tracker.reset)
            self.session = CameraSessionState(session_id=uuid4().hex, running=True, source=source, camera_connected=False)
            self._capture_attached = False
            self._last_frame_sequence = 0
            self._last_helmet_diagnostic_log.clear()
            self._oversized_person_capture_session_id = None
        await self.event_hub.publish("status", self.camera_status())
        return self.session

    async def stop(self) -> CameraSessionState:
        async with self._process_lock:
            self.safety_engine.reset()
            if self.tracker is not None:
                await asyncio.to_thread(self.tracker.reset)
            self.session = CameraSessionState()
            self._capture_attached = False
            self._last_frame_sequence = 0
            self._last_helmet_diagnostic_log.clear()
            self._oversized_person_capture_session_id = None
        await self.event_hub.publish("status", self.camera_status())
        return self.session

    async def attach_capture(self, session_id: str) -> None:
        async with self._process_lock:
            if not self.session.running or session_id != self.session.session_id:
                raise ValueError("camera session is not active")
            if not self.inference_configured:
                raise RuntimeError("inference is not configured")
            if self._capture_attached:
                raise RuntimeError("another capture client is attached")
            self._capture_attached = True
            self.session = replace(self.session, camera_connected=True)
        await self.event_hub.publish("status", self.camera_status())

    async def detach_capture(self) -> None:
        async with self._process_lock:
            self._capture_attached = False
            if self.session.camera_connected:
                self.session = replace(self.session, camera_connected=False)
        await self.event_hub.publish("status", self.camera_status())

    async def accept_frame_sequence(self, session_id: str, sequence: int) -> None:
        async with self._process_lock:
            if not self.session.running or session_id != self.session.session_id or not self._capture_attached:
                raise ValueError("camera session is not attached")
            if sequence <= self._last_frame_sequence:
                raise ValueError("frame sequence is stale or duplicated")
            self._last_frame_sequence = sequence

    def camera_status(self) -> dict:
        state = ("connected" if self.session.camera_connected else "awaiting_capture_client") if self.session.running else "stopped"
        return {
            "session_id": self.session.session_id,
            "state": state,
            "source": self.session.source,
            "camera_connected": self.session.camera_connected,
            "inference_configured": self.inference_configured,
            "detail": ("Browser capture connected." if self.session.camera_connected else "Session awaiting browser capture.") if self.session.running else "Monitoring is stopped.",
        }

    async def process_detections(
        self,
        detections: Sequence[Detection],
        *,
        visible_classes_by_track: Mapping[int, Iterable[str]] | None = None,
        frame_shape: tuple[int, int] | None = None,
        timestamp: datetime | None = None,
        sequence: int | None = None,
    ) -> dict:
        """Process a frame's M4 detections; public for integration and tests."""
        async with self._process_lock:
            return await self._process_detections_locked(
                detections, visible_classes_by_track=visible_classes_by_track,
                frame_shape=frame_shape, timestamp=timestamp, sequence=sequence,
            )

    async def process_frame(self, frame, *, sequence: int | None = None, profile: dict | None = None) -> dict:
        """Run an explicitly configured M4 detector/tracker, then M5.

        Model inference executes off the event loop so a slow CPU frame cannot
        block websocket I/O. Calls are serialized per stream to protect tracker
        state. This method does not capture frames or establish PPE visibility.
        """
        if not self.inference_configured:
            raise RuntimeError("inference is not configured; inject an M4 detector and tracker first")
        frame_started_ns = time.perf_counter_ns() if profile is not None else 0
        stage_started_ns = frame_started_ns
        frame_info = validate_frame(frame)
        if profile is not None:
            profile["backend_frame_validation_ms"] = (time.perf_counter_ns() - stage_started_ns) / 1_000_000
        async with self._process_lock:
            def infer_and_track():
                detected = self.detector.detect(frame, profile=profile) if profile is not None else self.detector.detect(frame)
                track_started_ns = time.perf_counter_ns() if profile is not None else 0
                tracked = self.tracker.update(detected, (frame_info.height, frame_info.width))
                if profile is not None:
                    profile["tracking_ms"] = (time.perf_counter_ns() - track_started_ns) / 1_000_000
                    visibility_started_ns = time.perf_counter_ns()
                visibility = {}
                visible_classes: dict[int, set[str]] = {}
                if "helmet" in self.required_ppe:
                    visibility = assess_helmet_visibility(
                        frame,
                        tracked,
                        model_input_size=getattr(self.detector, "image_size", 416),
                    )
                    for track_id, assessment in visibility.items():
                        if assessment.observable:
                            visible_classes.setdefault(track_id, set()).add("helmet")
                    if profile is not None:
                        profile["helmet_visibility_ms"] = (time.perf_counter_ns() - visibility_started_ns) / 1_000_000
                elif profile is not None:
                    profile["helmet_visibility_ms"] = 0.0

                other_required = self.required_ppe - {"helmet"}
                ppe_visibility_started_ns = time.perf_counter_ns() if profile is not None else 0
                ppe_visibility = assess_ppe_visibility(
                    frame,
                    tracked,
                    other_required,
                    model_input_size=getattr(self.detector, "image_size", 416),
                )
                for track_id, assessments in ppe_visibility.items():
                    for item, assessment in assessments.items():
                        if assessment.observable:
                            visible_classes.setdefault(track_id, set()).add(item)
                if profile is not None:
                    profile["ppe_visibility_ms"] = (time.perf_counter_ns() - ppe_visibility_started_ns) / 1_000_000
                return tracked, visible_classes, visibility

            tracked, visible_classes, visibility = await asyncio.to_thread(infer_and_track)
            session_id = self.session.session_id
            if session_id and self._oversized_person_capture_session_id != session_id:
                try:
                    captured = await asyncio.to_thread(
                        self._capture_oversized_person,
                        frame,
                        tracked,
                        frame_info.width,
                        frame_info.height,
                        sequence,
                        session_id,
                    )
                    if captured:
                        self._oversized_person_capture_session_id = session_id
                except Exception:
                    logger.exception("oversized_person_diagnostic_capture_failed session_id=%s", session_id)
            result = await self._process_detections_locked(
                tracked, visible_classes_by_track=visible_classes,
                frame_shape=(frame_info.height, frame_info.width), timestamp=None, sequence=sequence, profile=profile,
            )
            if "helmet" in self.required_ppe:
                final_items = {
                    worker.get("track_id"): worker.get("items", {}).get("helmet", {})
                    for worker in result["compliance"]["workers"]
                }
                now = time.monotonic()
                for track_id, assessment in visibility.items():
                    item = final_items.get(track_id, {})
                    state = item.get("state", "unavailable")
                    final_reason = item.get("reason")
                    signature = f"{assessment.reason}|{state}|{final_reason}"
                    previous = self._last_helmet_diagnostic_log.get(track_id)
                    if previous is None or previous[0] != signature or now - previous[1] >= 3.0:
                        diagnostic = asdict(assessment)
                        diagnostic.update({
                            "session_id": self.session.session_id,
                            "sequence": sequence,
                            "helmet_state": state,
                            "helmet_reason": final_reason,
                        })
                        logger.info("helmet_visibility_diagnostic=%s", json.dumps(diagnostic, separators=(",", ":")))
                        self._last_helmet_diagnostic_log[track_id] = (signature, now)
            if profile is not None:
                profile["monitoring_service_total_ms"] = (time.perf_counter_ns() - frame_started_ns) / 1_000_000
            return result

    def _capture_oversized_person(
        self,
        frame,
        tracked: Sequence[Detection],
        frame_width: int,
        frame_height: int,
        sequence: int | None,
        session_id: str,
    ) -> bool:
        """Save one representative source frame when a Person box spans >=80% width."""
        if frame_width <= 0 or frame_height <= 0:
            return False
        people = [detection for detection in tracked if detection.class_id == 0]
        if not people:
            return False
        person = max(people, key=lambda detection: (detection.bbox_xyxy[2] - detection.bbox_xyxy[0]) / frame_width)
        x1, y1, x2, y2 = person.bbox_xyxy
        width_fraction = (x2 - x1) / frame_width
        if width_fraction < 0.80:
            return False

        try:
            import cv2
        except ImportError as exc:
            raise RuntimeError("OpenCV is required to save oversized Person diagnostics") from exc

        output_dir = self.oversized_person_diagnostic_dir
        output_dir.mkdir(parents=True, exist_ok=True)
        stem = f"{session_id}_sequence_{sequence if sequence is not None else 'unknown'}"
        source_path = output_dir / f"{stem}_source.png"
        annotated_path = output_dir / f"{stem}_person_box.png"
        metadata_path = output_dir / f"{stem}.json"
        annotated = frame.copy()
        box = tuple(int(round(value)) for value in (x1, y1, x2, y2))
        cv2.rectangle(annotated, (box[0], box[1]), (box[2], box[3]), (0, 190, 230), 3)
        label = f"Person {person.confidence:.3f} | track {person.track_id if person.track_id is not None else 'untracked'}"
        cv2.putText(annotated, label, (max(0, box[0]), max(24, box[1] - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 190, 230), 2, cv2.LINE_AA)
        if not cv2.imwrite(str(source_path), frame) or not cv2.imwrite(str(annotated_path), annotated):
            raise OSError("OpenCV could not write oversized Person diagnostic images")
        metadata = {
            "session_id": session_id,
            "sequence": sequence,
            "frame_width": frame_width,
            "frame_height": frame_height,
            "person_bbox_xyxy_source_pixels": [float(value) for value in person.bbox_xyxy],
            "person_width_fraction": width_fraction,
            "track_id": person.track_id,
            "confidence": float(person.confidence),
            "box_source": "YOLO detector output; ByteTrack adapter adds track_id without changing bbox_xyxy",
            "source_frame_file": source_path.name,
            "annotated_frame_file": annotated_path.name,
        }
        metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        logger.info("oversized_person_diagnostic_capture=%s", json.dumps(metadata, separators=(",", ":")))
        return True

    async def _process_detections_locked(
        self,
        detections: Sequence[Detection],
        *,
        visible_classes_by_track: Mapping[int, Iterable[str]] | None,
        frame_shape: tuple[int, int] | None,
        timestamp: datetime | None,
        sequence: int | None,
        profile: dict | None = None,
    ) -> dict:
        safety_started_ns = time.perf_counter_ns() if profile is not None else 0
        evaluation = self.safety_engine.evaluate(
            detections,
            visible_classes_by_track=visible_classes_by_track,
            frame_shape=frame_shape,
            timestamp=timestamp,
            profile=profile,
        )
        if profile is not None:
            profile["safety_engine_total_ms"] = (time.perf_counter_ns() - safety_started_ns) / 1_000_000
        payload_started_ns = time.perf_counter_ns() if profile is not None else 0
        detections_payload = {
            "session_id": self.session.session_id,
            "sequence": sequence,
            "processed_at": evaluation.timestamp.isoformat(),
            "detections": [_detection_summary(row) for row in detections],
        }
        compliance_payload = {
            "session_id": self.session.session_id,
            "sequence": sequence,
            "workers": [
                {
                    "track_id": person.track_id,
                    "state": person.state.value,
                    "reason": person.reason,
                    "required_items": sorted(person.required_items),
                    "items": {
                        name: {
                            "state": item.state.value,
                            "reason": item.reason,
                            "detections": [_detection_summary(row) for row in item.detections],
                        }
                        for name, item in person.items.items()
                    },
                    "person_detection": _detection_summary(person.person_detection),
                }
                for person in evaluation.people
            ],
        }
        if profile is not None:
            profile["payload_build_ms"] = (time.perf_counter_ns() - payload_started_ns) / 1_000_000
            profile["event_publication_ms"] = 0.0
            profile["incident_persistence_ms"] = 0.0
            profile["event_publication_count"] = 0
            publish_started_ns = time.perf_counter_ns()
        await self.event_hub.publish("detections", detections_payload)
        if profile is not None:
            profile["event_publication_ms"] += (time.perf_counter_ns() - publish_started_ns) / 1_000_000
            profile["event_publication_count"] += 1
            publish_started_ns = time.perf_counter_ns()
        await self.event_hub.publish("compliance", compliance_payload)
        if profile is not None:
            profile["event_publication_ms"] += (time.perf_counter_ns() - publish_started_ns) / 1_000_000
            profile["event_publication_count"] += 1
        incident_updates = []
        for event in evaluation.events:
            event_payload = event.to_dict()
            persistence_started_ns = time.perf_counter_ns() if profile is not None else 0
            incident = await asyncio.to_thread(self.repository.record_safety_event, event_payload, self.camera_id)
            if profile is not None:
                profile["incident_persistence_ms"] += (time.perf_counter_ns() - persistence_started_ns) / 1_000_000
                publish_started_ns = time.perf_counter_ns()
            await self.event_hub.publish("safety_event", event_payload)
            if profile is not None:
                profile["event_publication_ms"] += (time.perf_counter_ns() - publish_started_ns) / 1_000_000
                profile["event_publication_count"] += 1
            if incident is not None:
                incident_updates.append(incident)
                if profile is not None:
                    publish_started_ns = time.perf_counter_ns()
                await self.event_hub.publish("incident", incident)
                if profile is not None:
                    profile["event_publication_ms"] += (time.perf_counter_ns() - publish_started_ns) / 1_000_000
                    profile["event_publication_count"] += 1
        return {
            "timestamp": evaluation.timestamp.isoformat(),
            "detections": detections_payload,
            "compliance": compliance_payload,
            "safety_events": [event.to_dict() for event in evaluation.events],
            "incidents": incident_updates,
        }
