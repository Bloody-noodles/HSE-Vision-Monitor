import unittest
from datetime import datetime, timezone

from backend.app.safety.association import (
    AssociationOutcome,
    AssociationConfig,
    PersonPPEAssociator,
)
from backend.app.safety.engine import (
    ComplianceState,
    EventAction,
    PPEItemState,
    PPERequirements,
    SafetyEngine,
    TemporalConfig,
)
from backend.app.safety.zones import SafetyZone, point_in_polygon
from backend.app.vision.schemas import CLASS_NAMES, Detection


def person(track_id, bbox=(0, 0, 100, 200), confidence=0.95):
    return Detection(0, "person", confidence, bbox, track_id)


def ppe(name, bbox, confidence=0.9):
    class_id = CLASS_NAMES.index(name)
    return Detection(class_id, name, confidence, bbox)


def visible(*tracks, items=("helmet",)):
    return {track_id: set(items) for track_id in tracks}


class PersonPPEAssociationTests(unittest.TestCase):
    def test_two_workers_receive_only_their_own_ppe(self):
        rows = [
            person(11, (0, 0, 100, 200)),
            person(22, (150, 0, 250, 200)),
            ppe("helmet", (30, 5, 70, 35)),
            ppe("safety_vest", (170, 50, 230, 140)),
        ]
        result = PersonPPEAssociator().associate(rows)
        self.assertEqual(len(result.assigned[0]["helmet"]), 1)
        self.assertEqual(len(result.assigned[1]["safety_vest"]), 1)
        attached = [row for row in result.records if row.outcome == AssociationOutcome.ATTACHED]
        self.assertEqual(len(attached), 2)
        self.assertEqual(len({row.detection_index for row in attached}), 2)

    def test_overlapping_workers_make_shared_ppe_ambiguous(self):
        rows = [
            person(11, (0, 0, 100, 200)),
            person(22, (20, 0, 120, 200)),
            ppe("helmet", (40, 5, 60, 35)),
        ]
        result = PersonPPEAssociator().associate(rows)
        self.assertFalse(result.assigned[0])
        self.assertFalse(result.assigned[1])
        self.assertEqual(result.uncertain_classes[0], frozenset({"helmet"}))
        self.assertEqual(result.uncertain_classes[1], frozenset({"helmet"}))
        self.assertEqual(result.records[-1].outcome, AssociationOutcome.AMBIGUOUS)

    def test_low_confidence_person_or_ppe_cannot_prove_presence(self):
        associator = PersonPPEAssociator(AssociationConfig(min_person_confidence=0.5, min_ppe_confidence=0.5))
        low_person = associator.associate([person(5, confidence=0.3), ppe("helmet", (30, 5, 70, 35))])
        low_ppe = associator.associate([person(5), ppe("helmet", (30, 5, 70, 35), confidence=0.3)])
        self.assertEqual(low_person.records[0].outcome, AssociationOutcome.LOW_CONFIDENCE)
        self.assertEqual(low_ppe.records[0].outcome, AssociationOutcome.LOW_CONFIDENCE)
        self.assertFalse(low_person.assigned[0])
        self.assertFalse(low_ppe.assigned[0])

    def test_rejects_duplicate_track_ids_for_two_persons_in_one_frame(self):
        with self.assertRaises(ValueError):
            PersonPPEAssociator().associate([person(7), person(7, (150, 0, 250, 200))])


class PPEComplianceTests(unittest.TestCase):
    def test_default_absence_is_indeterminate_until_visibility_is_explicit(self):
        engine = SafetyEngine(PPERequirements(default_required=frozenset({"helmet"})))
        result = engine.evaluate([person(1)])
        self.assertEqual(result.people[0].items["helmet"].state, PPEItemState.UNKNOWN)
        self.assertEqual(result.people[0].state, ComplianceState.INDETERMINATE)
        self.assertFalse(result.events)

    def test_configured_requirements_can_differ_by_temporary_track(self):
        requirements = PPERequirements(
            default_required=frozenset({"helmet"}),
            per_track_required={22: frozenset({"mask", "goggles"})},
        )
        engine = SafetyEngine(requirements)
        result = engine.evaluate([person(11), person(22, (150, 0, 250, 200))])
        self.assertEqual(result.people[0].required_items, frozenset({"helmet"}))
        self.assertEqual(result.people[1].required_items, frozenset({"mask", "goggles"}))
        self.assertNotIn("person", result.people[0].required_items)

    def test_only_explicitly_observable_absence_becomes_missing(self):
        engine = SafetyEngine(
            PPERequirements(default_required=frozenset({"helmet"})),
            temporal_config=TemporalConfig(confirmation_frames=1),
        )
        result = engine.evaluate([person(3)], visible_classes_by_track=visible(3))
        self.assertEqual(result.people[0].items["helmet"].state, PPEItemState.MISSING)
        self.assertEqual(result.people[0].state, ComplianceState.NON_COMPLIANT)
        self.assertEqual(result.events[0].violation_type, "PPE_MISSING_HELMET")
        self.assertIsNone(result.events[0].confidence)

    def test_low_confidence_or_ambiguous_detection_stays_unknown(self):
        engine = SafetyEngine(
            PPERequirements(default_required=frozenset({"helmet"})),
            temporal_config=TemporalConfig(confirmation_frames=1),
        )
        low = engine.evaluate(
            [person(1), ppe("helmet", (30, 5, 70, 35), confidence=0.1)],
            visible_classes_by_track=visible(1),
        )
        self.assertEqual(low.people[0].items["helmet"].state, PPEItemState.UNKNOWN)
        self.assertFalse(low.events)

        overlap_engine = SafetyEngine(
            PPERequirements(default_required=frozenset({"helmet"})),
            temporal_config=TemporalConfig(confirmation_frames=1),
        )
        ambiguous = overlap_engine.evaluate(
            [person(11), person(22, (20, 0, 120, 200)), ppe("helmet", (40, 5, 60, 35))],
            visible_classes_by_track=visible(11, 22),
        )
        self.assertTrue(all(row.items["helmet"].state == PPEItemState.UNKNOWN for row in ambiguous.people))
        self.assertFalse(ambiguous.events)

    def test_missing_track_id_never_emits_a_violation(self):
        engine = SafetyEngine(
            PPERequirements(default_required=frozenset({"helmet"})),
            temporal_config=TemporalConfig(confirmation_frames=1),
        )
        result = engine.evaluate([person(None)])
        self.assertEqual(result.people[0].state, ComplianceState.INDETERMINATE)
        self.assertEqual(result.people[0].items["helmet"].state, PPEItemState.UNKNOWN)
        self.assertFalse(result.events)

    def test_duplicate_suppression_and_resolution_after_restoration(self):
        engine = SafetyEngine(
            PPERequirements(default_required=frozenset({"helmet"})),
            temporal_config=TemporalConfig(confirmation_frames=3, recovery_frames=2),
        )
        missing = [person(9)]
        evidence = visible(9)
        for _ in range(2):
            self.assertFalse(engine.evaluate(missing, visible_classes_by_track=evidence).events)
        raised = engine.evaluate(missing, visible_classes_by_track=evidence)
        self.assertEqual(len(raised.events), 1)
        self.assertEqual(raised.events[0].action, EventAction.RAISED)
        self.assertEqual(raised.events[0].track_id, 9)
        self.assertIsNone(raised.events[0].confidence)
        self.assertEqual(raised.events[0].to_dict()["person_detection"]["track_id"], 9)
        for _ in range(4):
            self.assertFalse(engine.evaluate(missing, visible_classes_by_track=evidence).events)

        wearing = [person(9), ppe("helmet", (30, 5, 70, 35), confidence=0.94)]
        self.assertFalse(engine.evaluate(wearing).events)
        cleared = engine.evaluate(wearing)
        self.assertEqual(len(cleared.events), 1)
        self.assertEqual(cleared.events[0].action, EventAction.CLEARED)
        self.assertAlmostEqual(cleared.events[0].confidence, 0.94)
        self.assertEqual(len(cleared.events[0].ppe_detections), 1)
        self.assertFalse(engine.active_violation_keys)

    def test_unknown_observation_breaks_unconfirmed_consecutive_window(self):
        engine = SafetyEngine(
            PPERequirements(default_required=frozenset({"helmet"})),
            temporal_config=TemporalConfig(confirmation_frames=3),
        )
        missing = [person(9)]
        evidence = visible(9)
        engine.evaluate(missing, visible_classes_by_track=evidence)
        engine.evaluate(missing)  # Visibility is no longer established.
        self.assertFalse(engine.evaluate(missing, visible_classes_by_track=evidence).events)
        self.assertFalse(engine.evaluate(missing, visible_classes_by_track=evidence).events)
        self.assertEqual(len(engine.evaluate(missing, visible_classes_by_track=evidence).events), 1)

    def test_timezone_is_required_for_supplied_event_timestamps(self):
        engine = SafetyEngine()
        with self.assertRaises(ValueError):
            engine.evaluate([], timestamp=datetime(2026, 1, 1))
        self.assertEqual(engine.evaluate([], timestamp=datetime(2026, 1, 1, tzinfo=timezone.utc)).timestamp.tzinfo, timezone.utc)


class RestrictedZoneTests(unittest.TestCase):
    def setUp(self):
        self.zone = SafetyZone(
            "zone-a",
            "Loading bay",
            ((0.5, 0.5), (0.9, 0.5), (0.9, 0.9), (0.5, 0.9)),
            severity="amber",
        )

    def test_point_in_polygon_includes_boundary(self):
        self.assertTrue(point_in_polygon((0.5, 0.7), self.zone.polygon))
        self.assertTrue(point_in_polygon((0.7, 0.7), self.zone.polygon))
        self.assertFalse(point_in_polygon((0.2, 0.2), self.zone.polygon))

    def test_entry_is_confirmed_and_cleared_with_temporal_persistence(self):
        engine = SafetyEngine(
            temporal_config=TemporalConfig(confirmation_frames=2, recovery_frames=2),
            zones=(self.zone,),
        )
        inside = [person(4, (60, 40, 80, 70))]  # bottom-centre = (0.70, 0.70)
        outside = [person(4, (10, 10, 20, 30))]
        self.assertFalse(engine.evaluate(inside, frame_shape=(100, 100)).events)
        raised = engine.evaluate(inside, frame_shape=(100, 100))
        self.assertEqual(raised.events[0].violation_type, "RESTRICTED_ZONE_ENTRY")
        self.assertEqual(raised.events[0].severity, "amber")
        self.assertFalse(engine.evaluate(inside, frame_shape=(100, 100)).events)
        self.assertFalse(engine.evaluate(outside, frame_shape=(100, 100)).events)
        cleared = engine.evaluate(outside, frame_shape=(100, 100))
        self.assertEqual(cleared.events[0].action, EventAction.CLEARED)

    def test_missing_id_or_low_confidence_is_unknown_and_never_alerts(self):
        engine = SafetyEngine(zones=(self.zone,), temporal_config=TemporalConfig(confirmation_frames=1))
        for candidate in (person(None, (60, 40, 80, 70)), person(8, (60, 40, 80, 70), confidence=0.1)):
            result = engine.evaluate([candidate], frame_shape=(100, 100))
            self.assertIsNone(result.zone_observations[0].inside)
            self.assertFalse(result.events)

    def test_requires_frame_shape_when_zones_are_configured(self):
        engine = SafetyEngine(zones=(self.zone,))
        with self.assertRaises(ValueError):
            engine.evaluate([person(1)])


if __name__ == "__main__":
    unittest.main()
