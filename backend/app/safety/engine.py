"""Configurable PPE compliance and temporal violation engine."""

from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from types import MappingProxyType
from typing import Iterable, Mapping, Sequence
from uuid import uuid4
import time

from backend.app.safety.association import (
    PPE_CLASS_NAMES,
    AssociationConfig,
    AssociationResult,
    PersonPPEAssociator,
)
from backend.app.safety.zones import RestrictedZoneEngine, SafetyZone, ZoneObservation
from backend.app.vision.schemas import Detection


class PPEItemState(str, Enum):
    PRESENT = "present"
    MISSING = "missing"
    UNKNOWN = "unknown"


class ComplianceState(str, Enum):
    COMPLIANT = "compliant"
    NON_COMPLIANT = "non_compliant"
    INDETERMINATE = "indeterminate"


class EventAction(str, Enum):
    RAISED = "raised"
    CLEARED = "cleared"


@dataclass(frozen=True, slots=True)
class PPERequirements:
    """Default site PPE requirements plus temporary-track overrides.

    Empty defaults mean no item is asserted to be required. An override can
    explicitly require a different set for a temporary track; it is not a
    worker identity and must be refreshed when tracking sessions reset.
    """

    default_required: frozenset[str] = frozenset()
    per_track_required: Mapping[int, frozenset[str]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        default = frozenset(self.default_required)
        self._validate_names(default)
        overrides = {}
        for track_id, required in self.per_track_required.items():
            if isinstance(track_id, bool) or not isinstance(track_id, int) or track_id < 1:
                raise ValueError("requirement override keys must be positive temporary track IDs")
            required_set = frozenset(required)
            self._validate_names(required_set)
            overrides[track_id] = required_set
        object.__setattr__(self, "default_required", default)
        object.__setattr__(self, "per_track_required", MappingProxyType(overrides))

    @staticmethod
    def _validate_names(names: Iterable[str]) -> None:
        invalid = set(names) - set(PPE_CLASS_NAMES)
        if invalid:
            raise ValueError(f"requirements must use PPE classes only; unsupported: {sorted(invalid)}")

    def for_track(self, track_id: int | None) -> frozenset[str]:
        if track_id is not None and track_id in self.per_track_required:
            return self.per_track_required[track_id]
        return self.default_required


@dataclass(frozen=True, slots=True)
class TemporalConfig:
    confirmation_frames: int = 3
    recovery_frames: int = 2

    def __post_init__(self) -> None:
        if isinstance(self.confirmation_frames, bool) or not isinstance(self.confirmation_frames, int) or self.confirmation_frames < 1:
            raise ValueError("confirmation_frames must be at least one")
        if isinstance(self.recovery_frames, bool) or not isinstance(self.recovery_frames, int) or self.recovery_frames < 1:
            raise ValueError("recovery_frames must be at least one")


@dataclass(frozen=True, slots=True)
class PPEItemAssessment:
    item: str
    state: PPEItemState
    detections: tuple[Detection, ...] = ()
    reason: str | None = None


@dataclass(frozen=True, slots=True)
class PersonAssessment:
    track_id: int | None
    person_detection: Detection
    required_items: frozenset[str]
    items: Mapping[str, PPEItemAssessment]
    state: ComplianceState
    reason: str | None = None


@dataclass(frozen=True, slots=True)
class SafetyEvent:
    event_id: str
    action: EventAction
    violation_type: str
    track_id: int
    timestamp: datetime
    confidence: float | None
    person_detection: Detection
    ppe_detections: tuple[Detection, ...] = ()
    zone_id: str | None = None
    zone_name: str | None = None
    severity: str = "red"
    ppe_item: str | None = None

    def to_dict(self) -> dict:
        return {
            "event_id": self.event_id,
            "action": self.action.value,
            "violation_type": self.violation_type,
            "track_id": self.track_id,
            "timestamp": self.timestamp.isoformat(),
            "confidence": self.confidence,
            "person_detection": self.person_detection.to_dict(),
            "ppe_detections": [detection.to_dict() for detection in self.ppe_detections],
            "zone_id": self.zone_id,
            "zone_name": self.zone_name,
            "severity": self.severity,
            "ppe_item": self.ppe_item,
        }


@dataclass(frozen=True, slots=True)
class SafetyEvaluation:
    timestamp: datetime
    people: tuple[PersonAssessment, ...]
    zone_observations: tuple[ZoneObservation, ...]
    events: tuple[SafetyEvent, ...]
    associations: AssociationResult


@dataclass(slots=True)
class _ViolationState:
    missing_frames: int = 0
    recovery_frames: int = 0
    active: bool = False


@dataclass(slots=True)
class _ZoneState:
    entry_frames: int = 0
    exit_frames: int = 0
    active: bool = False


def _validate_visibility(visible_classes_by_track: Mapping[int, Iterable[str]] | None) -> dict[int, frozenset[str]]:
    validated = {}
    for track_id, classes in (visible_classes_by_track or {}).items():
        if isinstance(track_id, bool) or not isinstance(track_id, int) or track_id < 1:
            raise ValueError("visibility evidence keys must be positive temporary track IDs")
        class_set = frozenset(classes)
        PPERequirements._validate_names(class_set)
        validated[track_id] = class_set
    return validated


def _utc_timestamp(value: datetime | None) -> datetime:
    if value is None:
        return datetime.now(timezone.utc)
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError("timestamp must include a timezone")
    return value.astimezone(timezone.utc)


class SafetyEngine:
    """Evaluate PPE state and configured zones without camera or persistence IO.

    PPE absence is only ``missing`` when the caller explicitly lists that item
    as observable in ``visible_classes_by_track``. No image-space visibility
    classifier is implied by detector output alone.
    """

    def __init__(
        self,
        requirements: PPERequirements | None = None,
        association_config: AssociationConfig | None = None,
        temporal_config: TemporalConfig | None = None,
        zones: Sequence[SafetyZone] = (),
    ) -> None:
        self.requirements = requirements or PPERequirements()
        effective_association_config = association_config or AssociationConfig()
        self.associator = PersonPPEAssociator(effective_association_config)
        self.temporal = temporal_config or TemporalConfig()
        self.zone_engine = RestrictedZoneEngine(zones, effective_association_config.min_person_confidence)
        self._violations: dict[tuple[int, str], _ViolationState] = {}
        self._zone_states: dict[tuple[int, str], _ZoneState] = {}

    def evaluate(
        self,
        detections: Sequence[Detection],
        *,
        visible_classes_by_track: Mapping[int, Iterable[str]] | None = None,
        frame_shape: tuple[int, int] | None = None,
        timestamp: datetime | None = None,
        profile: dict | None = None,
    ) -> SafetyEvaluation:
        now = _utc_timestamp(timestamp)
        visibility = _validate_visibility(visible_classes_by_track)
        association_started_ns = time.perf_counter_ns() if profile is not None else 0
        associations = self.associator.associate(detections)
        if profile is not None:
            profile["ppe_association_ms"] = (time.perf_counter_ns() - association_started_ns) / 1_000_000
            assessment_started_ns = time.perf_counter_ns()
        people = []
        events = []

        for person_index, person in enumerate(associations.people):
            required = self.requirements.for_track(person.track_id)
            evidence = associations.assigned.get(person_index, {})
            uncertain = associations.uncertain_classes.get(person_index, frozenset())
            item_assessments = {}
            for item in sorted(required):
                found = evidence.get(item, ())
                if found:
                    item_assessment = PPEItemAssessment(item, PPEItemState.PRESENT, found)
                elif item in uncertain:
                    item_assessment = PPEItemAssessment(item, PPEItemState.UNKNOWN, reason="ambiguous_or_low_confidence_detection")
                elif person.track_id is None:
                    item_assessment = PPEItemAssessment(item, PPEItemState.UNKNOWN, reason="person_track_id_missing")
                elif item in visibility.get(person.track_id, frozenset()):
                    item_assessment = PPEItemAssessment(item, PPEItemState.MISSING, reason="observable_but_not_detected")
                else:
                    item_assessment = PPEItemAssessment(item, PPEItemState.UNKNOWN, reason="visibility_not_established")
                item_assessments[item] = item_assessment
                if person.track_id is not None:
                    events.extend(self._update_ppe_state(person, item_assessment, now))

            if person.track_id is None:
                overall = ComplianceState.INDETERMINATE
                reason = "person_track_id_missing"
            elif not required:
                overall = ComplianceState.INDETERMINATE
                reason = "no_requirements_configured"
            elif any(item.state == PPEItemState.MISSING for item in item_assessments.values()):
                overall = ComplianceState.NON_COMPLIANT
                reason = None
            elif all(item.state == PPEItemState.PRESENT for item in item_assessments.values()):
                overall = ComplianceState.COMPLIANT
                reason = None
            else:
                overall = ComplianceState.INDETERMINATE
                reason = "one_or_more_required_items_unknown"
            people.append(
                PersonAssessment(
                    track_id=person.track_id,
                    person_detection=person,
                    required_items=required,
                    items=MappingProxyType(item_assessments),
                    state=overall,
                    reason=reason,
                )
            )

        observed_tracks = {person.track_id for person in associations.people if person.track_id is not None}
        for (track_id, _item), state in self._violations.items():
            if track_id not in observed_tracks:
                state.missing_frames = 0
                state.recovery_frames = 0

        zone_observations: tuple[ZoneObservation, ...] = ()
        if self.zone_engine.zones:
            if frame_shape is None:
                raise ValueError("frame_shape is required when restricted zones are configured")
            zone_observations = self.zone_engine.observe(associations.people, frame_shape)
            for observation in zone_observations:
                events.extend(self._update_zone_state(observation, now))
                if observation.track_id is not None and observation.inside is None:
                    state = self._zone_states.get((observation.track_id, observation.zone_id))
                    if state is not None:
                        state.entry_frames = 0
                        state.exit_frames = 0

        observed_zone_tracks = {
            (observation.track_id, observation.zone_id)
            for observation in zone_observations
            if observation.track_id is not None
        }
        for key, state in self._zone_states.items():
            if key not in observed_zone_tracks:
                state.entry_frames = 0
                state.exit_frames = 0

        result = SafetyEvaluation(now, tuple(people), zone_observations, tuple(events), associations)
        if profile is not None:
            profile["safety_assessment_ms"] = (time.perf_counter_ns() - assessment_started_ns) / 1_000_000
        return result

    def _update_ppe_state(
        self,
        person: Detection,
        assessment: PPEItemAssessment,
        now: datetime,
    ) -> list[SafetyEvent]:
        key = (person.track_id, assessment.item)
        state = self._violations.setdefault(key, _ViolationState())
        if assessment.state == PPEItemState.MISSING:
            state.missing_frames += 1
            state.recovery_frames = 0
            if not state.active and state.missing_frames >= self.temporal.confirmation_frames:
                state.active = True
                return [
                    SafetyEvent(
                        event_id=str(uuid4()),
                        action=EventAction.RAISED,
                        violation_type=f"PPE_MISSING_{assessment.item.upper()}",
                        track_id=person.track_id,
                        timestamp=now,
                        confidence=None,
                        person_detection=person,
                        ppe_item=assessment.item,
                    )
                ]
        elif assessment.state == PPEItemState.PRESENT:
            state.missing_frames = 0
            if state.active:
                state.recovery_frames += 1
                if state.recovery_frames >= self.temporal.recovery_frames:
                    state.active = False
                    state.recovery_frames = 0
                    return [
                        SafetyEvent(
                            event_id=str(uuid4()),
                            action=EventAction.CLEARED,
                            violation_type=f"PPE_MISSING_{assessment.item.upper()}",
                            track_id=person.track_id,
                            timestamp=now,
                            confidence=max(detection.confidence for detection in assessment.detections),
                            person_detection=person,
                            ppe_detections=assessment.detections,
                            ppe_item=assessment.item,
                        )
                    ]
            else:
                state.recovery_frames = 0
        else:
            # Unknown breaks a pending confirmation/recovery window but does not
            # erase a previously confirmed active violation.
            state.missing_frames = 0
            state.recovery_frames = 0
        return []

    def _update_zone_state(self, observation: ZoneObservation, now: datetime) -> list[SafetyEvent]:
        if observation.track_id is None or observation.inside is None:
            return []
        key = (observation.track_id, observation.zone_id)
        state = self._zone_states.setdefault(key, _ZoneState())
        if observation.inside:
            state.entry_frames += 1
            state.exit_frames = 0
            if not state.active and state.entry_frames >= self.temporal.confirmation_frames:
                state.active = True
                return [
                    SafetyEvent(
                        event_id=str(uuid4()),
                        action=EventAction.RAISED,
                        violation_type="RESTRICTED_ZONE_ENTRY",
                        track_id=observation.track_id,
                        timestamp=now,
                        confidence=observation.person_detection.confidence,
                        person_detection=observation.person_detection,
                        zone_id=observation.zone_id,
                        zone_name=observation.zone_name,
                        severity=observation.severity,
                    )
                ]
        else:
            state.entry_frames = 0
            if state.active:
                state.exit_frames += 1
                if state.exit_frames >= self.temporal.recovery_frames:
                    state.active = False
                    state.exit_frames = 0
                    return [
                        SafetyEvent(
                            event_id=str(uuid4()),
                            action=EventAction.CLEARED,
                            violation_type="RESTRICTED_ZONE_ENTRY",
                            track_id=observation.track_id,
                            timestamp=now,
                            confidence=observation.person_detection.confidence,
                            person_detection=observation.person_detection,
                            zone_id=observation.zone_id,
                            zone_name=observation.zone_name,
                            severity=observation.severity,
                        )
                    ]
            else:
                state.exit_frames = 0
        return []

    @property
    def active_violation_keys(self) -> frozenset[tuple[int, str]]:
        """Current active PPE/zone violation keys, for engine-level consumers."""
        ppe = {key for key, state in self._violations.items() if state.active}
        zones = {(track_id, f"ZONE:{zone_id}") for (track_id, zone_id), state in self._zone_states.items() if state.active}
        return frozenset(ppe | zones)

    def reset(self) -> None:
        """Clear temporal state at the end of a camera session."""
        self._violations.clear()
        self._zone_states.clear()
