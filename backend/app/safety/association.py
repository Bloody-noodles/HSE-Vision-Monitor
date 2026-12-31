"""Geometric person-to-PPE association, separate from model inference."""

from dataclasses import dataclass
from enum import Enum
from typing import Dict, Mapping, Sequence, Tuple

from backend.app.vision.schemas import CLASS_NAMES, Detection


PPE_CLASS_NAMES = CLASS_NAMES[1:]

# Normalized ROI: x-min, y-min, x-max, y-max relative to a person box.
# Slight extensions account for PPE boxes that straddle the person-box edge.
PPE_REGIONS: Mapping[str, Tuple[float, float, float, float]] = {
    "helmet": (0.12, -0.08, 0.88, 0.30),
    "safety_vest": (0.08, 0.18, 0.92, 0.76),
    "goggles": (0.14, 0.04, 0.86, 0.38),
    "gloves": (-0.16, 0.28, 1.16, 1.08),
    "boots": (0.08, 0.68, 0.92, 1.12),
    "mask": (0.18, 0.12, 0.82, 0.50),
}


class AssociationOutcome(str, Enum):
    ATTACHED = "attached"
    AMBIGUOUS = "ambiguous"
    LOW_CONFIDENCE = "low_confidence"
    UNASSIGNED = "unassigned"


@dataclass(frozen=True, slots=True)
class AssociationConfig:
    min_person_confidence: float = 0.25
    min_ppe_confidence: float = 0.25
    min_roi_coverage: float = 0.30
    ambiguity_margin: float = 0.10

    def __post_init__(self) -> None:
        for name in ("min_person_confidence", "min_ppe_confidence", "min_roi_coverage", "ambiguity_margin"):
            value = getattr(self, name)
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be between 0 and 1")


@dataclass(frozen=True, slots=True)
class PPEAssociation:
    detection_index: int
    class_name: str
    outcome: AssociationOutcome
    person_index: int | None
    candidate_person_indices: Tuple[int, ...]
    score: float | None


@dataclass(frozen=True, slots=True)
class AssociationResult:
    people: Tuple[Detection, ...]
    assigned: Mapping[int, Mapping[str, Tuple[Detection, ...]]]
    uncertain_classes: Mapping[int, frozenset[str]]
    records: Tuple[PPEAssociation, ...]


def _intersection_over_detection(
    person: Detection,
    item: Detection,
    class_name: str,
) -> float:
    px1, py1, px2, py2 = person.bbox_xyxy
    ix1, iy1, ix2, iy2 = item.bbox_xyxy
    left, top, right, bottom = PPE_REGIONS[class_name]
    roi = (
        px1 + left * (px2 - px1),
        py1 + top * (py2 - py1),
        px1 + right * (px2 - px1),
        py1 + bottom * (py2 - py1),
    )
    intersection_width = max(0.0, min(ix2, roi[2]) - max(ix1, roi[0]))
    intersection_height = max(0.0, min(iy2, roi[3]) - max(iy1, roi[1]))
    item_area = (ix2 - ix1) * (iy2 - iy1)
    return (intersection_width * intersection_height) / item_area


class PersonPPEAssociator:
    """Attach each usable PPE box to at most one person, or mark it uncertain."""

    def __init__(self, config: AssociationConfig | None = None) -> None:
        self.config = config or AssociationConfig()

    def associate(self, detections: Sequence[Detection]) -> AssociationResult:
        people = tuple(detection for detection in detections if detection.class_id == 0)
        if len({person.track_id for person in people if person.track_id is not None}) != sum(
            person.track_id is not None for person in people
        ):
            raise ValueError("person track IDs must be unique within a frame")

        people_by_class: Dict[int, Dict[str, list[Detection]]] = {
            index: {name: [] for name in PPE_CLASS_NAMES} for index in range(len(people))
        }
        uncertain: Dict[int, set[str]] = {index: set() for index in range(len(people))}
        records = []

        for detection_index, item in enumerate(detections):
            if item.class_id == 0:
                continue
            class_name = item.class_name
            candidates = [
                (index, _intersection_over_detection(person, item, class_name))
                for index, person in enumerate(people)
            ]
            candidates = [row for row in candidates if row[1] >= self.config.min_roi_coverage]
            candidates.sort(key=lambda row: row[1], reverse=True)
            if not candidates:
                records.append(PPEAssociation(detection_index, class_name, AssociationOutcome.UNASSIGNED, None, (), None))
                continue

            best_score = candidates[0][1]
            contenders = [
                index for index, score in candidates
                if best_score - score < self.config.ambiguity_margin
            ]
            if len(contenders) > 1:
                for index in contenders:
                    uncertain[index].add(class_name)
                records.append(
                    PPEAssociation(detection_index, class_name, AssociationOutcome.AMBIGUOUS, None, tuple(contenders), best_score)
                )
                continue

            person_index = candidates[0][0]
            if (
                item.confidence < self.config.min_ppe_confidence
                or people[person_index].confidence < self.config.min_person_confidence
            ):
                uncertain[person_index].add(class_name)
                records.append(
                    PPEAssociation(
                        detection_index,
                        class_name,
                        AssociationOutcome.LOW_CONFIDENCE,
                        None,
                        (person_index,),
                        best_score,
                    )
                )
                continue

            people_by_class[person_index][class_name].append(item)
            records.append(
                PPEAssociation(
                    detection_index,
                    class_name,
                    AssociationOutcome.ATTACHED,
                    person_index,
                    (person_index,),
                    best_score,
                )
            )

        assigned = {
            index: {name: tuple(items) for name, items in class_map.items() if items}
            for index, class_map in people_by_class.items()
        }
        return AssociationResult(
            people=people,
            assigned=assigned,
            uncertain_classes={index: frozenset(names) for index, names in uncertain.items()},
            records=tuple(records),
        )
