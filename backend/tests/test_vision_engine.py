import unittest
import importlib.util
from types import SimpleNamespace

import numpy as np

from backend.app.vision.detector import (
    DetectorError,
    YoloDetector,
    checkpoint_class_id_map,
    detections_from_result,
)
from backend.app.vision.preprocessing import (
    InvalidFrameError,
    compute_letterbox_transform,
    preprocess_frame,
    validate_frame,
)
from backend.app.vision.schemas import CLASS_NAMES, Detection
from backend.app.vision.tracker import ByteTrackAdapter, TrackAssignment, TrackerError


class FakeTrackerBackend:
    def __init__(self):
        self.reset_count = 0
        self.last_detections = None

    def update(self, detections, frame_shape):
        self.last_detections = list(detections)
        return [TrackAssignment(i, 17 + i) for i in range(len(detections))]

    def reset(self):
        self.reset_count += 1


def detection(class_id=0, confidence=0.9, bbox=(10, 20, 80, 120)):
    return Detection(class_id, CLASS_NAMES[class_id], confidence, bbox)


CHECKPOINT_NAMES = {
    0: "Boots",
    1: "Gloves",
    2: "Goggles",
    3: "Helmet",
    4: "Mask",
    5: "Person",
    6: "Safety Vest",
}


class DetectionSchemaTests(unittest.TestCase):
    def test_schema_serializes_source_frame_xyxy_and_optional_track(self):
        actual = detection().to_dict()
        self.assertEqual(actual["bbox_xyxy"], [10.0, 20.0, 80.0, 120.0])
        self.assertIsNone(actual["track_id"])

    def test_rejects_wrong_class_mapping_nonfinite_confidence_and_bad_box(self):
        with self.assertRaises(ValueError):
            Detection(0, "helmet", 0.9, (1, 1, 2, 2))
        with self.assertRaises(ValueError):
            Detection(0, "person", float("nan"), (1, 1, 2, 2))
        with self.assertRaises(ValueError):
            Detection(0, "person", 0.9, (2, 1, 2, 3))

    def test_ultralytics_output_is_normalized_and_letterbox_padding_is_removed(self):
        class Tensor:
            def __init__(self, value): self.value = value
            def detach(self): return self
            def cpu(self): return self
            def tolist(self): return self.value

        result = SimpleNamespace(boxes=SimpleNamespace(
            xyxy=Tensor([[100, 100, 300, 300]]), cls=Tensor([1]), conf=Tensor([0.75])
        ))
        transform = compute_letterbox_transform(640, 480, 416)
        rows = detections_from_result(result, transform, checkpoint_class_id_map(CHECKPOINT_NAMES))
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0].class_name, "gloves")
        self.assertEqual(rows[0].class_id, 4)
        self.assertAlmostEqual(rows[0].confidence, 0.75)
        self.assertAlmostEqual(rows[0].bbox_xyxy[0], 100 / transform.scale)

    def test_checkpoint_class_ids_map_by_embedded_name_to_all_canonical_ids(self):
        mapping = checkpoint_class_id_map(CHECKPOINT_NAMES)
        self.assertEqual(mapping, {0: 5, 1: 4, 2: 3, 3: 1, 4: 6, 5: 0, 6: 2})
        result = SimpleNamespace(boxes=SimpleNamespace(
            xyxy=[[10, 10, 20, 20]] * 7,
            cls=list(range(7)),
            conf=[0.9] * 7,
        ))
        rows = detections_from_result(result, compute_letterbox_transform(32, 32, 32), mapping)
        by_id = {row.class_id: row.class_name for row in rows}
        self.assertEqual(by_id, {index: name for index, name in enumerate(CLASS_NAMES)})
        self.assertEqual((rows[0].class_id, rows[0].class_name), (5, "boots"))
        self.assertEqual((rows[1].class_id, rows[1].class_name), (4, "gloves"))
        self.assertEqual((rows[3].class_id, rows[3].class_name), (1, "helmet"))
        self.assertEqual((rows[5].class_id, rows[5].class_name), (0, "person"))
        self.assertEqual((rows[6].class_id, rows[6].class_name), (2, "safety_vest"))

    def test_rejects_unknown_missing_duplicate_and_incomplete_checkpoint_mappings(self):
        invalid_mappings = [
            {**CHECKPOINT_NAMES, 0: "Forklift"},
            {key: value for key, value in CHECKPOINT_NAMES.items() if key != 6},
            {**CHECKPOINT_NAMES, 5: "Boots"},
            list(CHECKPOINT_NAMES.values())[:-1],
            {**CHECKPOINT_NAMES, 7: "Mask"},
        ]
        for names in invalid_mappings:
            with self.subTest(names=names), self.assertRaises(DetectorError):
                checkpoint_class_id_map(names)

    def test_rejects_model_class_outside_fixed_taxonomy(self):
        result = SimpleNamespace(boxes=SimpleNamespace(
            xyxy=[[1, 1, 2, 2]], cls=[99], conf=[0.9]
        ))
        with self.assertRaises(DetectorError):
            detections_from_result(result, compute_letterbox_transform(10, 10, 10), checkpoint_class_id_map(CHECKPOINT_NAMES))

    def test_detector_maps_checkpoint_person_and_ppe_before_tracking_and_association(self):
        class FakeModel:
            names = CHECKPOINT_NAMES

            def predict(self, **_kwargs):
                boxes = SimpleNamespace(
                    xyxy=np.array([
                        [130, 350, 180, 410],  # checkpoint ID 0: Boots
                        [160, 45, 200, 90],    # checkpoint ID 3: Helmet
                        [100, 30, 300, 410],   # checkpoint ID 5: Person
                    ], dtype=np.float32),
                    cls=np.array([0, 3, 5], dtype=np.float32),
                    conf=np.array([0.9, 0.92, 0.95], dtype=np.float32),
                )
                return [SimpleNamespace(boxes=boxes)]

        tracker_backend = FakeTrackerBackend()
        detector = YoloDetector(model=FakeModel(), image_size=416)
        detected = detector.detect(np.zeros((416, 416, 3), dtype=np.uint8))
        self.assertEqual([(row.class_id, row.class_name) for row in detected], [
            (5, "boots"), (1, "helmet"), (0, "person"),
        ])
        tracked = ByteTrackAdapter(tracker_backend).update(detected, (416, 416))
        self.assertEqual([row.class_name for row in tracker_backend.last_detections], ["person"])
        self.assertIsNone(tracked[0].track_id)  # Boots cannot become a person track.
        self.assertIsNone(tracked[1].track_id)
        self.assertEqual(tracked[2].track_id, 17)

        from backend.app.safety.association import PersonPPEAssociator
        associated = PersonPPEAssociator().associate(tracked)
        self.assertEqual(set(associated.assigned[0]), {"boots", "helmet"})
        self.assertEqual(associated.assigned[0]["boots"][0].class_id, 5)
        self.assertEqual(associated.assigned[0]["helmet"][0].class_id, 1)

    def test_detector_adapter_preprocesses_and_calls_injected_model(self):
        class FakeModel:
            names = CHECKPOINT_NAMES

            def __init__(self):
                self.kwargs = None

            def predict(self, **kwargs):
                self.kwargs = kwargs
                boxes = SimpleNamespace(
                    xyxy=np.array([[20, 70, 120, 170]], dtype=np.float32),
                    cls=np.array([5], dtype=np.float32),
                    conf=np.array([0.8], dtype=np.float32),
                )
                return [SimpleNamespace(boxes=boxes)]

        fake_model = FakeModel()
        detector = YoloDetector(model=fake_model, image_size=416)
        rows = detector.detect(np.zeros((480, 640, 3), dtype=np.uint8))
        self.assertEqual(len(rows), 1)
        self.assertEqual(fake_model.kwargs["source"].shape, (416, 416, 3))
        self.assertEqual(fake_model.kwargs["device"], "cpu")
        self.assertAlmostEqual(rows[0].bbox_xyxy[0], 20 / (416 / 640))
        self.assertEqual((rows[0].class_id, rows[0].class_name), (0, "person"))

    def test_warmup_initializes_predictor_then_applies_configured_cpu_threads(self):
        import os
        import torch

        class FakeModel:
            names = CHECKPOINT_NAMES

            def __init__(self):
                self.sources = []

            def predict(self, **kwargs):
                self.sources.append(kwargs["source"])
                # Ultralytics' first CPU prediction may reset this to its
                # hardware-derived default before the detector reapplies OMP.
                if len(self.sources) == 1:
                    torch.set_num_threads(3)
                boxes = SimpleNamespace(
                    xyxy=np.empty((0, 4), dtype=np.float32),
                    cls=np.empty((0,), dtype=np.float32),
                    conf=np.empty((0,), dtype=np.float32),
                )
                return [SimpleNamespace(boxes=boxes)]

        original_threads = torch.get_num_threads()
        model = FakeModel()
        detector = YoloDetector(model=model, image_size=416)
        try:
            with unittest.mock.patch.dict(os.environ, {"OMP_NUM_THREADS": "2"}):
                effective_threads = detector.warmup()
            self.assertEqual(len(model.sources), 1)
            self.assertEqual(model.sources[0].shape, (416, 416, 3))
            self.assertEqual(effective_threads, 2)
            self.assertEqual(torch.get_num_threads(), 2)
            detections = detector.detect(np.zeros((416, 416, 3), dtype=np.uint8))
            self.assertEqual(detections, [])
            self.assertEqual(torch.get_num_threads(), 2)
        finally:
            torch.set_num_threads(original_threads)


class FramePreprocessingTests(unittest.TestCase):
    def test_accepts_bgr_uint8_and_rejects_invalid_frames(self):
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        self.assertEqual(validate_frame(frame).width, 640)
        for invalid in (None, np.zeros((10, 10), dtype=np.uint8), np.zeros((10, 10, 4), dtype=np.uint8), np.zeros((10, 10, 3), dtype=np.float32)):
            with self.subTest(shape=getattr(invalid, "shape", None)):
                with self.assertRaises(InvalidFrameError):
                    validate_frame(invalid)

    def test_letterbox_transform_preserves_aspect_and_inverts_coordinates(self):
        transform = compute_letterbox_transform(640, 480, 416)
        self.assertEqual((transform.input_width, transform.input_height), (416, 416))
        self.assertEqual(transform.pad_top, 52)
        mapped = transform.to_source_xyxy((0, 52, 416, 364))
        for actual, expected in zip(mapped, (0, 0, 640, 480)):
            self.assertAlmostEqual(actual, expected)

    def test_opencv_preprocessing_returns_fixed_size_image(self):
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        output, transform = preprocess_frame(frame, 416)
        self.assertEqual(output.shape, (416, 416, 3))
        self.assertEqual(transform.pad_top, 52)


class TrackingTests(unittest.TestCase):
    def test_adapter_assigns_temporary_ids_and_reset_is_forwarded(self):
        backend = FakeTrackerBackend()
        tracker = ByteTrackAdapter(backend)
        result = tracker.update([detection(), detection(1, bbox=(100, 20, 150, 80))], (200, 200))
        self.assertEqual([row.track_id for row in result], [17, None])
        self.assertEqual([row.class_id for row in backend.last_detections], [0])
        tracker.reset()
        self.assertEqual(backend.reset_count, 1)

    def test_rejects_out_of_bounds_and_invalid_backend_assignments(self):
        tracker = ByteTrackAdapter(FakeTrackerBackend())
        with self.assertRaises(ValueError):
            tracker.update([detection(bbox=(-1, 1, 10, 10))], (100, 100))

        class BadBackend(FakeTrackerBackend):
            def update(self, detections, frame_shape):
                return [TrackAssignment(3, 1)]

        with self.assertRaises(TrackerError):
            ByteTrackAdapter(BadBackend()).update([detection()], (200, 200))

    def test_tracker_configuration_rejects_invalid_thresholds(self):
        from backend.app.vision.tracker import ByteTrackConfig

        with self.assertRaises(ValueError):
            ByteTrackConfig(track_low_thresh=0.4, track_high_thresh=0.2)

    @unittest.skipUnless(importlib.util.find_spec("ultralytics"), "Ultralytics not installed")
    def test_installed_bytetrack_keeps_id_across_synthetic_frames(self):
        tracker = ByteTrackAdapter.from_ultralytics()
        sequences = [
            [detection(bbox=(100, 80, 220, 400))],
            [detection(bbox=(104, 82, 224, 402))],
            [detection(bbox=(108, 84, 228, 404))],
        ]
        ids = [tracker.update(frame, (480, 640))[0].track_id for frame in sequences]
        self.assertIsNotNone(ids[1])
        self.assertEqual(ids[1], ids[2])
        tracker.reset()


if __name__ == "__main__":
    unittest.main()
