"""Conservative image-space evidence for whether a tracked person's head can be assessed.

This is a visibility heuristic, not an occlusion detector. It only authorizes a
Helmet absence assessment when the estimated head ROI is in-frame, large and
image-quality checks pass, and no known detection substantially overlaps it.
"""

from dataclasses import dataclass
from math import isfinite
from typing import Iterable, Sequence

from backend.app.safety.association import PPE_REGIONS
from backend.app.vision.preprocessing import validate_frame
from backend.app.vision.schemas import Detection


# Keep the estimate aligned with the existing helmet association ROI.
_HEAD_ROI = (0.12, -0.08, 0.88, 0.30)
_MIN_PERSON_CONFIDENCE = 0.25  # same existing association floor
_MIN_MODEL_ROI_WIDTH = 24.0
_MIN_MODEL_ROI_HEIGHT = 24.0
_MIN_LUMINANCE = 28.0
_MAX_LUMINANCE = 228.0
_MIN_CONTRAST_STDDEV = 10.0
_MIN_LAPLACIAN_VARIANCE = 12.0
_KNOWN_OCCLUSION_COVERAGE = 0.10


@dataclass(frozen=True, slots=True)
class HelmetVisibility:
    track_id: int | None
    observable: bool
    reason: str
    roi_xyxy: tuple[float, float, float, float] | None = None
    roi_size_px: tuple[float, float] | None = None
    roi_size_model_px: tuple[float, float] | None = None
    person_confidence: float | None = None
    overlap_coverage_max: float | None = None
    mean_luminance: float | None = None
    contrast_stddev: float | None = None
    laplacian_variance: float | None = None


@dataclass(frozen=True, slots=True)
class PPEVisibility:
    """Conservative image-space evidence for one tracked person's PPE region.

    This heuristic establishes that a configured region is in-frame and has
    enough size and image quality to assess. It cannot prove semantic
    visibility or detect every form of occlusion; ambiguous PPE associations
    remain Unknown in SafetyEngine regardless of this evidence.
    """

    track_id: int | None
    item: str
    observable: bool
    reason: str
    roi_xyxy: tuple[float, float, float, float] | None = None
    roi_size_px: tuple[float, float] | None = None
    roi_size_model_px: tuple[float, float] | None = None
    person_confidence: float | None = None
    overlap_coverage_max: float | None = None
    mean_luminance: float | None = None
    contrast_stddev: float | None = None
    laplacian_variance: float | None = None


def _coverage(box: tuple[float, float, float, float], roi: tuple[float, float, float, float]) -> float:
    x1 = max(box[0], roi[0])
    y1 = max(box[1], roi[1])
    x2 = min(box[2], roi[2])
    y2 = min(box[3], roi[3])
    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area = max(0.0, roi[2] - roi[0]) * max(0.0, roi[3] - roi[1])
    return intersection / area if area else 0.0


def assess_helmet_visibility(
    frame: object,
    detections: Sequence[Detection],
    *,
    model_input_size: int = 416,
) -> dict[int, HelmetVisibility]:
    """Return evidence keyed by temporary person track ID.

    Only observable results should be converted to ``visible_classes_by_track``
    for SafetyEngine. Missing IDs and every failed check remain unknown.
    """
    info = validate_frame(frame)
    if model_input_size <= 0:
        raise ValueError("model_input_size must be positive")

    try:
        import cv2
    except ImportError:
        return {
            person.track_id: HelmetVisibility(
                person.track_id, False, "image_quality_check_unavailable",
                person_confidence=person.confidence,
            )
            for person in detections
            if person.class_id == 0 and person.track_id is not None
        }

    scale = min(model_input_size / info.width, model_input_size / info.height)
    people = [(index, detection) for index, detection in enumerate(detections) if detection.class_id == 0]
    assessments: dict[int, HelmetVisibility] = {}

    for person_index, person in people:
        track_id = person.track_id
        if track_id is None:
            continue
        x1, y1, x2, y2 = person.bbox_xyxy
        width, height = x2 - x1, y2 - y1
        roi = (
            x1 + _HEAD_ROI[0] * width,
            y1 + _HEAD_ROI[1] * height,
            x1 + _HEAD_ROI[2] * width,
            y1 + _HEAD_ROI[3] * height,
        )

        roi_width = roi[2] - roi[0]
        roi_height = roi[3] - roi[1]
        roi_size_px = (roi_width, roi_height) if isfinite(roi_width) and isfinite(roi_height) else None
        roi_size_model_px = (roi_width * scale, roi_height * scale) if roi_size_px else None
        overlap_coverage_max = max(
            (
                _coverage(candidate.bbox_xyxy, roi)
                for index, candidate in enumerate(detections)
                if index != person_index
            ),
            default=0.0,
        ) if all(isfinite(value) for value in roi) else None
        mean_luminance = contrast_stddev = sharpness = None
        if all(isfinite(value) for value in roi):
            left, top, right, bottom = (int(round(value)) for value in roi)
            crop = frame[max(0, top):min(info.height, bottom), max(0, left):min(info.width, right)]
            if crop.size and crop.shape[0] >= 3 and crop.shape[1] >= 3:
                gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
                luminance, contrast = cv2.meanStdDev(gray)
                mean_luminance = float(luminance[0][0])
                contrast_stddev = float(contrast[0][0])
                sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())

        def assessment(reason: str, observable: bool = False) -> HelmetVisibility:
            return HelmetVisibility(
                track_id, observable, reason, roi, roi_size_px, roi_size_model_px,
                person.confidence, overlap_coverage_max, mean_luminance,
                contrast_stddev, sharpness,
            )

        if person.confidence < _MIN_PERSON_CONFIDENCE:
            assessments[track_id] = assessment("person_confidence_too_low")
            continue
        if not all(isfinite(value) for value in roi) or roi[2] <= roi[0] or roi[3] <= roi[1]:
            assessments[track_id] = assessment("invalid_head_region")
            continue
        if roi[0] < 0 or roi[1] < 0 or roi[2] > info.width or roi[3] > info.height:
            assessments[track_id] = assessment("head_region_cropped")
            continue
        if roi_width * scale < _MIN_MODEL_ROI_WIDTH or roi_height * scale < _MIN_MODEL_ROI_HEIGHT:
            assessments[track_id] = assessment("head_region_too_small")
            continue

        if overlap_coverage_max is not None and overlap_coverage_max >= _KNOWN_OCCLUSION_COVERAGE:
            assessments[track_id] = assessment("head_region_overlapped_by_detection")
            continue

        if mean_luminance is None or contrast_stddev is None or sharpness is None:
            assessments[track_id] = assessment("head_region_unavailable")
            continue
        if mean_luminance < _MIN_LUMINANCE or mean_luminance > _MAX_LUMINANCE:
            assessments[track_id] = assessment("head_region_poorly_illuminated")
        elif contrast_stddev < _MIN_CONTRAST_STDDEV:
            assessments[track_id] = assessment("head_region_low_contrast")
        elif sharpness < _MIN_LAPLACIAN_VARIANCE:
            assessments[track_id] = assessment("head_region_blurred")
        else:
            assessments[track_id] = assessment("head_region_observable_by_heuristic", observable=True)

    return assessments


def assess_ppe_visibility(
    frame: object,
    detections: Sequence[Detection],
    items: Iterable[str],
    *,
    model_input_size: int = 416,
) -> dict[int, dict[str, PPEVisibility]]:
    """Assess configured non-Helmet PPE regions for each tracked person.

    Each class uses the same normalized person-relative region as PPE
    association. A missing item can be considered only when its estimated
    region is fully inside the source frame, sufficiently large at the
    detector's existing input scale, not substantially overlapped by another
    detection, and passes the same image-quality gates used for Helmet.
    """
    configured_items = frozenset(items) - {"helmet"}
    unsupported = configured_items - set(PPE_REGIONS)
    if unsupported:
        raise ValueError(f"unsupported PPE visibility classes: {sorted(unsupported)}")
    if not configured_items:
        return {}

    info = validate_frame(frame)
    if model_input_size <= 0:
        raise ValueError("model_input_size must be positive")

    try:
        import cv2
    except ImportError:
        return {
            person.track_id: {
                item: PPEVisibility(person.track_id, item, False, "image_quality_check_unavailable", person_confidence=person.confidence)
                for item in configured_items
            }
            for person in detections
            if person.class_id == 0 and person.track_id is not None
        }

    scale = min(model_input_size / info.width, model_input_size / info.height)
    people = [(index, detection) for index, detection in enumerate(detections) if detection.class_id == 0]
    assessments: dict[int, dict[str, PPEVisibility]] = {}

    for person_index, person in people:
        if person.track_id is None:
            continue
        x1, y1, x2, y2 = person.bbox_xyxy
        width, height = x2 - x1, y2 - y1
        by_item: dict[str, PPEVisibility] = {}
        for item in sorted(configured_items):
            left_fraction, top_fraction, right_fraction, bottom_fraction = PPE_REGIONS[item]
            roi = (
                x1 + left_fraction * width,
                y1 + top_fraction * height,
                x1 + right_fraction * width,
                y1 + bottom_fraction * height,
            )
            roi_width, roi_height = roi[2] - roi[0], roi[3] - roi[1]
            finite_roi = all(isfinite(value) for value in roi)
            roi_size_px = (roi_width, roi_height) if finite_roi else None
            roi_size_model_px = (roi_width * scale, roi_height * scale) if finite_roi else None
            overlap_coverage_max = max(
                (
                    _coverage(candidate.bbox_xyxy, roi)
                    for index, candidate in enumerate(detections)
                    if index != person_index
                ),
                default=0.0,
            ) if finite_roi else None
            mean_luminance = contrast_stddev = sharpness = None
            if finite_roi:
                crop = frame[max(0, int(round(roi[1]))):min(info.height, int(round(roi[3]))),
                             max(0, int(round(roi[0]))):min(info.width, int(round(roi[2])))]
                if crop.size and crop.shape[0] >= 3 and crop.shape[1] >= 3:
                    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
                    luminance, contrast = cv2.meanStdDev(gray)
                    mean_luminance = float(luminance[0][0])
                    contrast_stddev = float(contrast[0][0])
                    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())

            def assessment(reason: str, observable: bool = False) -> PPEVisibility:
                return PPEVisibility(
                    person.track_id, item, observable, reason, roi, roi_size_px,
                    roi_size_model_px, person.confidence, overlap_coverage_max,
                    mean_luminance, contrast_stddev, sharpness,
                )

            if person.confidence < _MIN_PERSON_CONFIDENCE:
                by_item[item] = assessment("person_confidence_too_low")
            elif not finite_roi or roi[2] <= roi[0] or roi[3] <= roi[1]:
                by_item[item] = assessment("ppe_region_invalid")
            elif roi[0] < 0 or roi[1] < 0 or roi[2] > info.width or roi[3] > info.height:
                by_item[item] = assessment("ppe_region_cropped")
            elif roi_width * scale < _MIN_MODEL_ROI_WIDTH or roi_height * scale < _MIN_MODEL_ROI_HEIGHT:
                by_item[item] = assessment("ppe_region_too_small")
            elif overlap_coverage_max is not None and overlap_coverage_max >= _KNOWN_OCCLUSION_COVERAGE:
                by_item[item] = assessment("ppe_region_overlapped_by_detection")
            elif mean_luminance is None or contrast_stddev is None or sharpness is None:
                by_item[item] = assessment("ppe_region_unavailable")
            elif mean_luminance < _MIN_LUMINANCE or mean_luminance > _MAX_LUMINANCE:
                by_item[item] = assessment("ppe_region_poorly_illuminated")
            elif contrast_stddev < _MIN_CONTRAST_STDDEV:
                by_item[item] = assessment("ppe_region_low_contrast")
            elif sharpness < _MIN_LAPLACIAN_VARIANCE:
                by_item[item] = assessment("ppe_region_blurred")
            else:
                by_item[item] = assessment("ppe_region_observable_by_heuristic", observable=True)
        assessments[person.track_id] = by_item

    return assessments
