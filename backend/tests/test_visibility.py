import unittest

import numpy as np

from backend.app.safety.engine import PPEItemState, PPERequirements, SafetyEngine, TemporalConfig
from backend.app.safety.visibility import assess_helmet_visibility, assess_ppe_visibility
from backend.app.vision.schemas import Detection


def person(track_id, bbox=(40, 30, 120, 190), confidence=0.9):
    return Detection(0, "person", confidence, bbox, track_id)


def helmet(bbox=(55, 20, 100, 55), confidence=0.9):
    return Detection(1, "helmet", confidence, bbox)


def detailed_frame(seed=7):
    # Deterministic texture clears contrast and sharpness checks in the ROI.
    return np.random.default_rng(seed).integers(0, 256, (240, 200, 3), dtype=np.uint8)


class HelmetVisibilityTests(unittest.TestCase):
    def test_visible_head_without_helmet_becomes_missing_after_three_frames(self):
        frame = detailed_frame()
        worker = person(5)
        assessment = assess_helmet_visibility(frame, [worker])[5]
        self.assertTrue(assessment.observable)

        engine = SafetyEngine(
            PPERequirements(default_required=frozenset({"helmet"})),
            temporal_config=TemporalConfig(confirmation_frames=3),
        )
        self.assertFalse(engine.evaluate([worker], visible_classes_by_track={5: {"helmet"}}).events)
        self.assertFalse(engine.evaluate([worker], visible_classes_by_track={5: {"helmet"}}).events)
        raised = engine.evaluate([worker], visible_classes_by_track={5: {"helmet"}})
        self.assertEqual(raised.people[0].items["helmet"].state, PPEItemState.MISSING)
        self.assertEqual(raised.events[0].violation_type, "PPE_MISSING_HELMET")

    def test_detected_helmet_is_present(self):
        worker = person(5)
        detected = helmet()
        assessment = assess_helmet_visibility(detailed_frame(), [worker, detected])[5]
        engine = SafetyEngine(PPERequirements(default_required=frozenset({"helmet"})))
        result = engine.evaluate([worker, detected], visible_classes_by_track={5: {"helmet"}} if assessment.observable else None)
        self.assertEqual(result.people[0].items["helmet"].state, PPEItemState.PRESENT)
        self.assertFalse(result.events)

    def test_cropped_head_stays_unknown(self):
        worker = person(5, bbox=(40, 5, 120, 190))
        assessment = assess_helmet_visibility(detailed_frame(), [worker])[5]
        self.assertFalse(assessment.observable)
        self.assertEqual(assessment.reason, "head_region_cropped")
        self.assertEqual(assessment.person_confidence, worker.confidence)
        self.assertIsNotNone(assessment.roi_size_px)
        self.assertIsNotNone(assessment.roi_size_model_px)
        self.assertIsNotNone(assessment.mean_luminance)
        self.assertIsNotNone(assessment.contrast_stddev)
        self.assertIsNotNone(assessment.laplacian_variance)

    def test_overlapping_person_makes_head_observation_uncertain(self):
        first = person(5, bbox=(40, 30, 120, 190))
        second = person(6, bbox=(55, 15, 110, 105))
        assessments = assess_helmet_visibility(detailed_frame(), [first, second])
        self.assertFalse(assessments[5].observable)
        self.assertEqual(assessments[5].reason, "head_region_overlapped_by_detection")
        self.assertGreaterEqual(assessments[5].overlap_coverage_max, 0.10)

    def test_dark_or_flat_region_stays_unknown_and_cannot_raise(self):
        frame = np.zeros((240, 200, 3), dtype=np.uint8)
        worker = person(5)
        assessment = assess_helmet_visibility(frame, [worker])[5]
        self.assertFalse(assessment.observable)
        self.assertEqual(assessment.reason, "head_region_poorly_illuminated")
        self.assertEqual(assessment.mean_luminance, 0.0)
        self.assertEqual(assessment.contrast_stddev, 0.0)

        engine = SafetyEngine(
            PPERequirements(default_required=frozenset({"helmet"})),
            temporal_config=TemporalConfig(confirmation_frames=1),
        )
        result = engine.evaluate([worker])
        self.assertEqual(result.people[0].items["helmet"].state, PPEItemState.UNKNOWN)
        self.assertFalse(result.events)

    def test_multiple_workers_are_assessed_independently(self):
        frame = detailed_frame()
        workers = [
            person(5, bbox=(15, 30, 75, 190)),
            person(6, bbox=(120, 30, 185, 190)),
        ]
        assessments = assess_helmet_visibility(frame, workers)
        self.assertEqual(set(assessments), {5, 6})
        self.assertTrue(assessments[5].observable)
        self.assertTrue(assessments[6].observable)

    def test_ambiguous_helmet_association_stays_unknown_without_violation(self):
        workers = [
            person(5, bbox=(20, 30, 120, 190)),
            person(6, bbox=(40, 30, 140, 190)),
        ]
        # The shared Helmet box can geometrically belong to either worker.
        detected = helmet(bbox=(60, 20, 100, 55))
        engine = SafetyEngine(
            PPERequirements(default_required=frozenset({"helmet"})),
            temporal_config=TemporalConfig(confirmation_frames=1),
        )
        result = engine.evaluate(
            workers + [detected],
            visible_classes_by_track={5: {"helmet"}, 6: {"helmet"}},
        )
        self.assertTrue(all(row.items["helmet"].state == PPEItemState.UNKNOWN for row in result.people))
        self.assertFalse(result.events)


class PPEVisibilityTests(unittest.TestCase):
    def test_all_configured_non_helmet_regions_are_assessed_independently(self):
        frame = np.random.default_rng(19).integers(0, 256, (480, 480, 3), dtype=np.uint8)
        worker = Detection(0, "person", 0.95, (80, 50, 400, 410), 12)

        assessments = assess_ppe_visibility(
            frame, [worker], {"safety_vest", "goggles", "gloves", "boots", "mask"},
        )

        self.assertEqual(set(assessments[12]), {"safety_vest", "goggles", "gloves", "boots", "mask"})
        self.assertTrue(all(item.observable for item in assessments[12].values()))

    def test_multiple_workers_keep_distinct_compliance_states(self):
        frame = np.random.default_rng(23).integers(0, 256, (480, 480, 3), dtype=np.uint8)
        first = Detection(0, "person", 0.95, (30, 30, 150, 430), 21)
        second = Detection(0, "person", 0.95, (250, 30, 370, 430), 22)
        goggles = Detection(3, "goggles", 0.95, (60, 45, 120, 105))
        visibility = assess_ppe_visibility(frame, [first, second, goggles], {"goggles"})
        engine = SafetyEngine(PPERequirements(default_required=frozenset({"goggles"})))
        visible_by_track = {
            track_id: {item for item, assessment in rows.items() if assessment.observable}
            for track_id, rows in visibility.items()
        }

        result = engine.evaluate([first, second, goggles], visible_classes_by_track=visible_by_track)

        self.assertEqual(result.people[0].items["goggles"].state, PPEItemState.PRESENT)
        self.assertEqual(result.people[0].state.value, "compliant")
        self.assertEqual(result.people[1].items["goggles"].state, PPEItemState.MISSING)
        self.assertEqual(result.people[1].state.value, "non_compliant")

    def test_cropped_or_poor_quality_ppe_region_stays_unknown(self):
        textured = np.random.default_rng(20).integers(0, 256, (480, 480, 3), dtype=np.uint8)
        cropped_worker = Detection(0, "person", 0.95, (0, 50, 320, 410), 13)
        cropped = assess_ppe_visibility(textured, [cropped_worker], {"gloves"})[13]["gloves"]
        self.assertFalse(cropped.observable)
        self.assertEqual(cropped.reason, "ppe_region_cropped")

        dark_worker = Detection(0, "person", 0.95, (80, 50, 400, 410), 14)
        dark = assess_ppe_visibility(np.zeros_like(textured), [dark_worker], {"mask"})[14]["mask"]
        self.assertFalse(dark.observable)
        self.assertEqual(dark.reason, "ppe_region_poorly_illuminated")

    def test_overlapping_worker_does_not_prove_region_visibility(self):
        frame = np.random.default_rng(21).integers(0, 256, (480, 480, 3), dtype=np.uint8)
        first = Detection(0, "person", 0.95, (80, 50, 400, 410), 15)
        second = Detection(0, "person", 0.95, (160, 100, 350, 350), 16)
        assessments = assess_ppe_visibility(frame, [first, second], {"safety_vest"})
        self.assertFalse(assessments[15]["safety_vest"].observable)
        self.assertEqual(assessments[15]["safety_vest"].reason, "ppe_region_overlapped_by_detection")

    def test_ambiguous_ppe_association_remains_unknown(self):
        frame = np.random.default_rng(22).integers(0, 256, (480, 480, 3), dtype=np.uint8)
        workers = [
            Detection(0, "person", 0.95, (80, 50, 400, 410), 17),
            Detection(0, "person", 0.95, (80, 50, 400, 410), 18),
        ]
        shared = Detection(3, "goggles", 0.9, (150, 75, 220, 120))
        engine = SafetyEngine(
            PPERequirements(default_required=frozenset({"goggles"})),
            temporal_config=TemporalConfig(confirmation_frames=1),
        )
        assess_ppe_visibility(frame, workers, {"goggles"})
        result = engine.evaluate(
            workers + [shared],
            visible_classes_by_track={17: {"goggles"}, 18: {"goggles"}},
        )
        self.assertTrue(all(row.items["goggles"].state == PPEItemState.UNKNOWN for row in result.people))
        self.assertFalse(result.events)


if __name__ == "__main__":
    unittest.main()
