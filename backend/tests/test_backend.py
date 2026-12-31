import asyncio
from pathlib import Path
import tempfile
import unittest

from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from backend.app.core.config import AppConfig
from backend.app.api.frame_transport import InvalidFramePacket, parse_frame_packet
from backend.app.main import create_app
from backend.app.safety.engine import TemporalConfig
from backend.app.vision.detector import YoloDetector
from backend.app.vision.schemas import Detection
from backend.app.vision.tracker import ByteTrackAdapter, TrackAssignment


class BackendApiTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.database = Path(self.temp_dir.name) / "incidents.sqlite3"
        self.config = AppConfig(database_path=self.database)
        self.app = create_app(self.config)
        self.client_context = TestClient(self.app)
        self.client = self.client_context.__enter__()

    def tearDown(self):
        self.client_context.__exit__(None, None, None)
        self.temp_dir.cleanup()

    def test_health_status_and_explicit_inactive_configuration(self):
        health = self.client.get("/api/health", headers={"Origin": "http://127.0.0.1:5173"})
        self.assertEqual(health.status_code, 200)
        self.assertEqual(health.json()["status"], "ok")
        self.assertEqual(health.headers["access-control-allow-origin"], "http://127.0.0.1:5173")
        status = self.client.get("/api/status").json()
        self.assertFalse(status["ppe_monitoring"]["active"])
        self.assertEqual(status["ppe_monitoring"]["required_classes"], [])
        self.assertFalse(status["zone_monitoring"]["active"])
        self.assertFalse(status["inference"]["configured"])

    def test_camera_lifecycle_does_not_claim_camera_or_inference_is_running(self):
        started = self.client.post("/api/camera/start", json={"source": "browser"})
        self.assertEqual(started.status_code, 200)
        self.assertEqual(started.json()["state"], "awaiting_capture_client")
        self.assertFalse(started.json()["camera_connected"])
        self.assertFalse(started.json()["inference_configured"])
        stopped = self.client.post("/api/camera/stop")
        self.assertEqual(stopped.json()["state"], "stopped")

    def test_websocket_attach_reports_unconfigured_inference_separately_from_camera(self):
        sid = self.client.post("/api/camera/start", json={}).json()["session_id"]
        with self.client.websocket_connect("/ws/monitor", headers={"origin": "http://127.0.0.1:5173"}) as websocket:
            self.assertEqual(websocket.receive_json()["type"], "status")
            websocket.send_json({"type": "attach_camera", "version": 1, "payload": {"session_id": sid}})
            message = websocket.receive_json()
            self.assertEqual(message["type"], "error")
            self.assertEqual(message["payload"]["code"], "inference_unavailable")
            self.assertIn("inference is not configured", message["payload"]["detail"])

    def test_websocket_accepts_both_local_frontend_origins(self):
        for origin in ("http://127.0.0.1:5173", "http://localhost:5173"):
            with self.subTest(origin=origin):
                with self.client.websocket_connect("/ws/monitor", headers={"origin": origin}) as websocket:
                    self.assertEqual(websocket.receive_json()["type"], "status")

    def test_websocket_rejects_untrusted_origin(self):
        with self.assertRaises(WebSocketDisconnect) as caught:
            with self.client.websocket_connect("/ws/monitor", headers={"origin": "https://untrusted.example"}):
                pass
        self.assertEqual(caught.exception.code, 1008)

    def test_websocket_rejects_absent_origin(self):
        with self.assertRaises(WebSocketDisconnect) as caught:
            with self.client.websocket_connect("/ws/monitor"):
                pass
        self.assertEqual(caught.exception.code, 1008)

    def test_injected_m4_pipeline_processes_synthetic_frame_without_model_or_camera(self):
        service = self.app.state.monitoring
        person = Detection(0, "person", 0.9, (5, 5, 70, 90))

        class Frame:
            shape = (100, 100, 3)
            dtype = "uint8"

        class FakeDetector:
            def detect(self, _frame):
                return [person]

        class FakeTracker:
            def update(self, rows, _shape):
                return [row.with_track_id(31) for row in rows]

            def reset(self):
                return None

        service.set_vision_pipeline(FakeDetector(), FakeTracker())

        async def process_fake_frame():
            return await service.process_frame(Frame(), sequence=12)

        processed = self.client.portal.call(process_fake_frame)
        self.assertTrue(service.inference_configured)
        self.assertEqual(processed["detections"]["sequence"], 12)
        self.assertEqual(processed["detections"]["detections"][0]["track_id"], 31)
        self.assertEqual(processed["compliance"]["workers"][0]["state"], "indeterminate")

    def test_checkpoint_mapping_flows_through_compliance_incident_and_websocket_payloads(self):
        import numpy as np
        from types import SimpleNamespace

        self.client.put("/api/config/ppe", json={"required_classes": ["boots", "helmet"]})
        service = self.app.state.monitoring
        service.temporal_config = TemporalConfig(confirmation_frames=1, recovery_frames=1)
        service.safety_engine.temporal = service.temporal_config

        class FakeModel:
            names = {
                0: "Boots", 1: "Gloves", 2: "Goggles", 3: "Helmet",
                4: "Mask", 5: "Person", 6: "Safety Vest",
            }

            def predict(self, **_kwargs):
                boxes = SimpleNamespace(
                    xyxy=np.array([
                        [130, 350, 180, 410],
                        [160, 45, 200, 90],
                        [100, 30, 300, 410],
                    ], dtype=np.float32),
                    cls=np.array([0, 3, 5], dtype=np.float32),
                    conf=np.array([0.9, 0.92, 0.95], dtype=np.float32),
                )
                return [SimpleNamespace(boxes=boxes)]

        class FakeTrackerBackend:
            def update(self, rows, _shape):
                self.rows = list(rows)
                return [TrackAssignment(0, 17)] if rows else []

            def reset(self):
                pass

        tracker_backend = FakeTrackerBackend()
        detector = YoloDetector(model=FakeModel(), image_size=416)
        tracker = ByteTrackAdapter(tracker_backend)
        service.set_vision_pipeline(detector, tracker)
        frame = np.zeros((416, 416, 3), dtype=np.uint8)

        with self.client.websocket_connect("/ws/monitor", headers={"origin": "http://127.0.0.1:5173"}) as websocket:
            self.assertEqual(websocket.receive_json()["type"], "status")

            async def infer_frame():
                return await service.process_frame(frame, sequence=10)

            processed = self.client.portal.call(infer_frame)
            detection_message = websocket.receive_json()
            compliance_message = websocket.receive_json()
            self.assertEqual(detection_message["type"], "detections")
            self.assertEqual(
                [(row["class_id"], row["class_name"]) for row in detection_message["payload"]["detections"]],
                [(5, "boots"), (1, "helmet"), (0, "person")],
            )
            self.assertEqual(compliance_message["type"], "compliance")
            worker = compliance_message["payload"]["workers"][0]
            self.assertEqual(worker["track_id"], 17)
            self.assertEqual(worker["state"], "compliant")
            self.assertEqual(worker["items"]["boots"]["state"], "present")
            self.assertEqual(worker["items"]["helmet"]["state"], "present")
            tracked = [Detection(**{
                "class_id": row["class_id"], "class_name": row["class_name"],
                "confidence": row["confidence"], "bbox_xyxy": tuple(row["bbox_xyxy"]),
                "track_id": row["track_id"],
            }) for row in processed["detections"]["detections"]]

            service.set_requirements({"mask"})

            async def evaluate_visible_missing_mask():
                return await service.process_detections(
                    tracked, visible_classes_by_track={17: {"mask"}},
                    frame_shape=(416, 416), sequence=11,
                )

            violation = self.client.portal.call(evaluate_visible_missing_mask)
            self.assertEqual(violation["safety_events"][0]["violation_type"], "PPE_MISSING_MASK")
            self.assertEqual(violation["safety_events"][0]["track_id"], 17)
            self.assertEqual(websocket.receive_json()["type"], "detections")
            self.assertEqual(websocket.receive_json()["type"], "compliance")
            self.assertEqual(websocket.receive_json()["type"], "safety_event")
            incident_message = websocket.receive_json()
            self.assertEqual(incident_message["type"], "incident")
            self.assertEqual(incident_message["payload"]["event_type"], "PPE_MISSING_MASK")
            incident = self.client.get("/api/incidents", params={"event_type": "PPE_MISSING_MASK"}).json()["items"][0]
            self.assertEqual(incident["track_id"], 17)
            self.assertEqual(incident["metadata"]["person_detection"]["class_name"], "person")

    def test_configuration_validation_and_zone_persistence(self):
        bad = self.client.put("/api/config/ppe", json={"required_classes": ["person"]})
        self.assertEqual(bad.status_code, 422)
        configured = self.client.put("/api/config/ppe", json={"required_classes": ["helmet", "boots"]})
        self.assertEqual(configured.status_code, 200)
        self.assertEqual(configured.json()["required_classes"], ["boots", "helmet"])

        invalid_zone = self.client.post("/api/zones", json={"zone_id": "z", "name": "zone", "polygon": [[-0.1, 0], [1, 0], [1, 1]]})
        self.assertEqual(invalid_zone.status_code, 422)
        zone = {"zone_id": "loading-bay", "name": "Loading bay", "polygon": [[0.1, 0.1], [0.8, 0.1], [0.8, 0.8]], "enabled": True, "severity": "amber"}
        saved = self.client.post("/api/zones", json=zone)
        self.assertEqual(saved.status_code, 200)
        self.assertEqual(self.client.get("/api/zones").json()["configured"], 1)
        self.assertTrue(self.client.get("/api/zones").json()["active"])

    def test_zone_delete_updates_persistence_and_monitoring_and_is_locked_while_running(self):
        zone = {"zone_id": "loading-bay", "name": "Loading bay", "polygon": [[0.1, 0.1], [0.8, 0.1], [0.8, 0.8]], "enabled": True, "severity": "amber"}
        self.assertEqual(self.client.post("/api/zones", json=zone).status_code, 200)
        self.assertEqual(len(self.app.state.monitoring.safety_engine.zone_engine.zones), 1)

        deleted = self.client.delete("/api/zones/loading-bay")
        self.assertEqual(deleted.status_code, 200)
        self.assertEqual(deleted.json(), {"deleted": "loading-bay"})
        self.assertEqual(self.client.get("/api/zones").json()["configured"], 0)
        self.assertEqual(len(self.app.state.monitoring.safety_engine.zone_engine.zones), 0)
        self.assertEqual(self.client.delete("/api/zones/loading-bay").status_code, 404)

        self.assertEqual(self.client.post("/api/zones", json=zone).status_code, 200)
        self.client.post("/api/camera/start", json={"source": "browser"})
        self.assertEqual(self.client.delete("/api/zones/loading-bay").status_code, 409)
        self.assertEqual(self.client.post("/api/camera/stop").status_code, 200)

    def test_zone_delete_cors_preflight_allows_browser_delete(self):
        response = self.client.options(
            "/api/zones/loading-bay",
            headers={
                "Origin": "http://127.0.0.1:5173",
                "Access-Control-Request-Method": "DELETE",
                "Access-Control-Request-Headers": "content-type",
            },
        )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.headers["access-control-allow-origin"], "http://127.0.0.1:5173")
        self.assertIn("DELETE", response.headers["access-control-allow-methods"])

    def test_synthetic_m5_event_creates_deduplicated_incident_and_can_be_reviewed(self):
        result = self.client.put("/api/config/ppe", json={"required_classes": ["helmet"]})
        self.assertEqual(result.status_code, 200)
        service = self.app.state.monitoring
        service.temporal_config = TemporalConfig(confirmation_frames=1, recovery_frames=1)
        service.safety_engine.temporal = service.temporal_config
        person = Detection(0, "person", 0.95, (10, 10, 80, 190), 17)

        async def send_synthetic_observation():
            return await service.process_detections([person], visible_classes_by_track={17: {"helmet"}}, frame_shape=(200, 100), sequence=4)

        processed = self.client.portal.call(send_synthetic_observation)
        self.assertEqual(processed["safety_events"][0]["violation_type"], "PPE_MISSING_HELMET")
        listed = self.client.get("/api/incidents", params={"event_type": "PPE_MISSING_HELMET", "track_id": 17}).json()
        self.assertEqual(listed["total"], 1)
        incident = listed["items"][0]
        self.assertEqual(incident["status"], "pending_review")
        self.assertEqual(incident["metadata"]["person_detection"]["track_id"], 17)

        duplicate = dict(processed["safety_events"][0], event_id="synthetic-repeat-event")
        service.repository.record_safety_event(duplicate, service.camera_id)
        after_duplicate = self.client.get("/api/incidents").json()
        self.assertEqual(after_duplicate["total"], 1)
        self.assertEqual(after_duplicate["items"][0]["occurrence_count"], 2)

        incident_id = incident["incident_id"]
        ack = self.client.post(f"/api/incidents/{incident_id}/acknowledge", json={"note": "Reviewed by operator"})
        self.assertEqual(ack.status_code, 200)
        self.assertEqual(ack.json()["status"], "acknowledged")
        resolved = self.client.post(f"/api/incidents/{incident_id}/resolve", json={"note": "Resolved"})
        self.assertEqual(resolved.status_code, 200)
        self.assertEqual(resolved.json()["status"], "resolved")
        self.assertIsNotNone(resolved.json()["resolved_at"])
        invalid_transition = self.client.post(f"/api/incidents/{incident_id}/acknowledge", json={})
        self.assertEqual(invalid_transition.status_code, 409)

    def test_m5_clear_event_resolves_incident_and_preserves_both_event_records(self):
        self.client.put("/api/config/ppe", json={"required_classes": ["helmet"]})
        service = self.app.state.monitoring
        service.safety_engine.temporal = TemporalConfig(confirmation_frames=1, recovery_frames=1)
        person = Detection(0, "person", 0.95, (10, 10, 80, 190), 27)
        helmet = Detection(1, "helmet", 0.92, (30, 15, 55, 45))

        async def raise_then_clear():
            await service.process_detections([person], visible_classes_by_track={27: {"helmet"}}, frame_shape=(200, 100))
            return await service.process_detections([person, helmet], frame_shape=(200, 100))

        cleared = self.client.portal.call(raise_then_clear)
        self.assertEqual(cleared["safety_events"][0]["action"], "cleared")
        incident = self.client.get("/api/incidents").json()["items"][0]
        self.assertEqual(incident["status"], "resolved")
        self.assertEqual([event["action"] for event in incident["events"]], ["raised", "cleared"])
        self.assertEqual(incident["events"][0]["metadata"]["action"], "raised")
        self.assertEqual(incident["events"][1]["metadata"]["action"], "cleared")

    def test_clear_resolved_history_deletes_only_resolved_incidents(self):
        repository = self.app.state.repository
        def create_incident(event_id, violation_type, track_id, timestamp):
            return repository.record_safety_event({
                "event_id": event_id, "action": "raised", "violation_type": violation_type,
                "track_id": track_id, "timestamp": timestamp, "confidence": 0.9,
                "severity": "red", "person_detection": {"track_id": track_id}, "ppe_detections": [],
            }, "camera-01")

        pending = create_incident("pending-event", "PENDING_TEST", 31, "2026-12-29T10:00:00+00:00")
        acknowledged = create_incident("acknowledged-event", "ACKNOWLEDGED_TEST", 33, "2026-12-29T10:30:00+00:00")
        repository.acknowledge(acknowledged["incident_id"], "Keep this record")
        resolved = create_incident("resolved-event", "RESOLVED_TEST", 32, "2026-12-29T11:00:00+00:00")
        repository.resolve(resolved["incident_id"], "Resolved")

        outstanding = self.client.get("/api/incidents", params={"status": "outstanding"}).json()
        self.assertEqual(outstanding["total"], 2)
        self.assertEqual({item["incident_id"] for item in outstanding["items"]}, {
            pending["incident_id"], acknowledged["incident_id"],
        })
        resolved_history = self.client.get("/api/incidents", params={"status": "resolved"}).json()
        self.assertEqual(resolved_history["total"], 1)

        cleared = self.client.delete("/api/incidents/resolved")
        self.assertEqual(cleared.status_code, 200)
        self.assertEqual(cleared.json()["deleted_count"], 1)
        self.assertEqual(self.client.get("/api/incidents", params={"status": "resolved"}).json()["total"], 0)
        self.assertEqual(self.client.get("/api/incidents", params={"status": "outstanding"}).json()["total"], 2)
        self.assertEqual(self.client.get(f"/api/incidents/{pending['incident_id']}").status_code, 200)
        preserved = self.client.get(f"/api/incidents/{acknowledged['incident_id']}").json()
        self.assertEqual(preserved["status"], "acknowledged")
        self.assertEqual(preserved["operator_note"], "Keep this record")
        self.assertEqual(self.client.get(f"/api/incidents/{resolved['incident_id']}").status_code, 404)

        # The deletion is persisted, and surviving records remain available
        # through a fresh repository connection (as after application restart).
        from backend.app.database.repository import SQLiteRepository
        reopened = SQLiteRepository(self.database)
        self.assertEqual(reopened.list_incidents(status="resolved")["total"], 0)
        self.assertEqual(reopened.list_incidents(status="outstanding")["total"], 2)
        self.assertEqual(reopened.get_incident(acknowledged["incident_id"])["events"][0]["action"], "raised")

    def test_missing_incident_and_invalid_api_inputs_return_client_errors(self):
        self.assertEqual(self.client.get("/api/incidents/not-real").status_code, 404)
        self.assertEqual(self.client.get("/api/incidents", params={"limit": 1000}).status_code, 422)
        self.assertEqual(self.client.post("/api/camera/start", json={"source": "webcam"}).status_code, 422)
        self.assertEqual(self.client.post("/api/incidents/not-real/resolve", json={}).status_code, 404)

    def test_incidents_and_configuration_survive_application_restart(self):
        self.client.put("/api/config/ppe", json={"required_classes": ["helmet"]})
        repository = self.app.state.repository
        event = {
            "event_id": "persisted-event", "action": "raised", "violation_type": "TEST_EVENT", "track_id": 3,
            "timestamp": "2026-12-17T10:00:00+00:00", "confidence": None, "severity": "red",
            "person_detection": {"track_id": 3}, "ppe_detections": [],
        }
        incident = repository.record_safety_event(event, "camera-01")
        self.client.post("/api/zones", json={
            "zone_id": "persisted-zone", "name": "Persisted", "polygon": [[0.1, 0.1], [0.9, 0.1], [0.9, 0.9]],
        })
        self.client_context.__exit__(None, None, None)

        restarted = TestClient(create_app(self.config))
        with restarted:
            rows = restarted.get("/api/incidents").json()
            self.assertEqual(rows["total"], 1)
            self.assertEqual(rows["items"][0]["incident_id"], incident["incident_id"])
            self.assertEqual(restarted.get("/api/config").json()["ppe"]["required_classes"], ["helmet"])
            self.assertEqual(restarted.get("/api/zones").json()["configured"], 1)
        # Avoid closing the same TestClient twice from tearDown.
        self.client_context = _NoopContext()

    def test_websocket_validates_messages_delivers_events_and_disconnects(self):
        self.client.put("/api/config/ppe", json={"required_classes": ["helmet"]})
        self.app.state.monitoring.safety_engine.temporal = TemporalConfig(confirmation_frames=1, recovery_frames=1)
        person = Detection(0, "person", 0.95, (10, 10, 80, 190), 17)
        with self.client.websocket_connect("/ws/monitor", headers={"origin": "http://127.0.0.1:5173"}) as websocket:
            status = websocket.receive_json()
            self.assertEqual(status["type"], "status")
            websocket.send_json({"type": "ping", "version": 1, "payload": {"n": 5}})
            self.assertEqual(websocket.receive_json()["type"], "pong")
            websocket.send_json({"type": "frame", "version": 1, "payload": {}})
            unsupported = websocket.receive_json()
            self.assertEqual(unsupported["type"], "error")

            async def publish_synthetic_m5_evaluation():
                return await self.app.state.monitoring.process_detections(
                    [person], visible_classes_by_track={17: {"helmet"}}, frame_shape=(200, 100), sequence=5,
                )

            self.client.portal.call(publish_synthetic_m5_evaluation)
            detection_message = websocket.receive_json()
            compliance_message = websocket.receive_json()
            safety_message = websocket.receive_json()
            incident_message = websocket.receive_json()
            self.assertEqual(detection_message["type"], "detections")
            self.assertEqual(compliance_message["type"], "compliance")
            self.assertEqual(safety_message["type"], "safety_event")
            self.assertEqual(safety_message["payload"]["violation_type"], "PPE_MISSING_HELMET")
            self.assertEqual(incident_message["type"], "incident")
        self.assertEqual(self.app.state.event_hub.subscriber_count, 0)

    def test_frame_packet_validation_and_synthetic_camera_websocket_ingress(self):
        import cv2
        import numpy as np
        import json

        frame = np.zeros((48, 64, 3), dtype=np.uint8)
        ok, encoded = cv2.imencode(".jpg", frame)
        self.assertTrue(ok)
        jpeg = encoded.tobytes()
        header = {"session_id": "session-a", "sequence": 1, "captured_at": "2026-12-17T10:00:00Z", "width": 64, "height": 48}
        encoded_header = json.dumps(header).encode("utf-8")
        packet = len(encoded_header).to_bytes(4, "big") + encoded_header + jpeg
        parsed = parse_frame_packet(packet)
        self.assertEqual(parsed.sequence, 1)
        with self.assertRaises(InvalidFramePacket):
            parse_frame_packet(packet[:-2])

        service = self.app.state.monitoring
        class FakeDetector:
            def detect(self, _frame):
                return [Detection(0, "person", 0.9, (5, 5, 40, 45))]
        class FakeTracker:
            def update(self, rows, _shape):
                return [row.with_track_id(8) for row in rows]
            def reset(self):
                return None
        service.set_vision_pipeline(FakeDetector(), FakeTracker())
        sid = self.client.post("/api/camera/start", json={}).json()["session_id"]
        header["session_id"] = sid
        encoded_header = json.dumps(header).encode("utf-8")
        packet = len(encoded_header).to_bytes(4, "big") + encoded_header + jpeg
        with self.client.websocket_connect("/ws/monitor", headers={"origin": "http://127.0.0.1:5173"}) as websocket:
            self.assertEqual(websocket.receive_json()["type"], "status")
            websocket.send_json({"type": "attach_camera", "version": 1, "payload": {"session_id": sid}})
            seen = set()
            while "camera_attached" not in seen:
                seen.add(websocket.receive_json()["type"])
            self.assertEqual(self.client.get("/api/camera/status").json()["state"], "connected")
            websocket.send_bytes(packet)
            seen.clear()
            while not {"detections", "compliance", "frame_result"}.issubset(seen):
                seen.add(websocket.receive_json()["type"])
            websocket.send_bytes(packet)
            stale = websocket.receive_json()
            self.assertEqual(stale["type"], "error")
            self.assertEqual(stale["payload"]["code"], "stale_or_invalid_frame")
        self.assertFalse(self.client.get("/api/camera/status").json()["camera_connected"])

    def test_process_frame_supplies_conservative_helmet_visibility_to_safety_engine(self):
        import numpy as np

        service = self.app.state.monitoring
        service.set_requirements({"helmet"})

        class BarePersonDetector:
            image_size = 416

            def detect(self, _frame):
                return [Detection(0, "person", 0.95, (40, 30, 120, 190))]

        class StablePersonTracker:
            def update(self, rows, _shape):
                return [row.with_track_id(8) for row in rows]

            def reset(self):
                return None

        service.set_vision_pipeline(BarePersonDetector(), StablePersonTracker())
        frame = np.random.default_rng(13).integers(0, 256, (240, 200, 3), dtype=np.uint8)

        async def process_three_observable_frames():
            results = []
            for sequence in (1, 2, 3):
                results.append(await service.process_frame(frame, sequence=sequence))
            return results

        results = self.client.portal.call(process_three_observable_frames)
        self.assertEqual(results[0]["compliance"]["workers"][0]["items"]["helmet"]["state"], "missing")
        self.assertFalse(results[0]["safety_events"])
        self.assertFalse(results[1]["safety_events"])
        self.assertEqual(results[2]["safety_events"][0]["violation_type"], "PPE_MISSING_HELMET")
        self.assertEqual(len(results[2]["incidents"]), 1)

    def test_configured_ppe_categories_flow_from_frame_visibility_to_incidents(self):
        import numpy as np

        required = {"helmet", "safety_vest", "goggles", "gloves", "boots", "mask"}
        configured = self.client.put("/api/config/ppe", json={"required_classes": sorted(required)})
        self.assertEqual(set(configured.json()["required_classes"]), required)
        service = self.app.state.monitoring
        service.temporal_config = TemporalConfig(confirmation_frames=3, recovery_frames=2)
        service.safety_engine.temporal = service.temporal_config

        class BarePersonDetector:
            image_size = 416

            def detect(self, _frame):
                return [Detection(0, "person", 0.95, (80, 50, 400, 410))]

        class StablePersonTracker:
            def update(self, rows, _shape):
                return [row.with_track_id(44) for row in rows]

            def reset(self):
                return None

        service.set_vision_pipeline(BarePersonDetector(), StablePersonTracker())
        frame = np.random.default_rng(31).integers(0, 256, (480, 480, 3), dtype=np.uint8)

        async def process_three_frames():
            return [await service.process_frame(frame, sequence=sequence) for sequence in (31, 32, 33, 34)]

        results = self.client.portal.call(process_three_frames)
        last = results[2]
        worker = last["compliance"]["workers"][0]
        self.assertEqual(worker["state"], "non_compliant")
        self.assertEqual({name for name, item in worker["items"].items() if item["state"] == "missing"}, required)
        self.assertEqual(
            {event["ppe_item"] for event in last["safety_events"] if event["action"] == "raised"},
            required,
        )
        self.assertEqual({row["event_type"] for row in last["incidents"]}, {
            f"PPE_MISSING_{name.upper()}" for name in required
        })
        self.assertTrue(all(row["track_id"] == 44 for row in last["incidents"]))
        for incident in last["incidents"]:
            self.assertEqual(incident["metadata"]["ppe_item"], incident["event_type"].removeprefix("PPE_MISSING_").lower())
        self.assertFalse(results[0]["safety_events"])
        self.assertFalse(results[1]["safety_events"])
        self.assertFalse(results[3]["safety_events"])
        self.assertFalse(results[3]["incidents"])
        self.assertEqual(self.client.get("/api/incidents", params={"status": "outstanding"}).json()["total"], 6)

    def test_resolved_violation_recurrence_creates_a_new_incident_and_ack_flow_is_unchanged(self):
        self.client.put("/api/config/ppe", json={"required_classes": ["helmet"]})
        service = self.app.state.monitoring
        service.safety_engine.temporal = TemporalConfig(confirmation_frames=1, recovery_frames=1)
        worker = Detection(0, "person", 0.95, (40, 30, 120, 190), 52)

        async def raise_clear_raise():
            first = await service.process_detections([worker], visible_classes_by_track={52: {"helmet"}})
            helmet = Detection(1, "helmet", 0.95, (55, 20, 100, 55))
            clear = await service.process_detections([worker, helmet])
            second = await service.process_detections([worker], visible_classes_by_track={52: {"helmet"}})
            return first, clear, second

        first, cleared, second = self.client.portal.call(raise_clear_raise)
        self.assertEqual(first["incidents"][0]["status"], "pending_review")
        self.assertEqual(cleared["incidents"][0]["status"], "resolved")
        self.assertEqual(second["incidents"][0]["status"], "pending_review")
        self.assertNotEqual(first["incidents"][0]["incident_id"], second["incidents"][0]["incident_id"])
        self.assertEqual(self.client.get("/api/incidents", params={"status": "outstanding"}).json()["total"], 1)
        incident_id = second["incidents"][0]["incident_id"]
        acknowledged = self.client.post(f"/api/incidents/{incident_id}/acknowledge", json={})
        self.assertEqual(acknowledged.status_code, 200)
        self.assertEqual(acknowledged.json()["status"], "acknowledged")

    def test_process_frame_keeps_uncertain_helmet_visibility_unknown_without_incident(self):
        import io
        import logging
        import numpy as np

        service = self.app.state.monitoring
        service.set_requirements({"helmet"})

        class BarePersonDetector:
            image_size = 416

            def detect(self, _frame):
                return [Detection(0, "person", 0.95, (40, 30, 120, 190))]

        class StablePersonTracker:
            def update(self, rows, _shape):
                return [row.with_track_id(8) for row in rows]

            def reset(self):
                return None

        service.set_vision_pipeline(BarePersonDetector(), StablePersonTracker())
        frame = np.zeros((240, 200, 3), dtype=np.uint8)

        async def process_uncertain_frames():
            return [
                await service.process_frame(frame, sequence=sequence)
                for sequence in (1, 2, 3, 4, 5)
            ]

        diagnostic_logger = logging.getLogger("backend.app.services.monitoring_service")
        diagnostic_handlers = [handler for handler in diagnostic_logger.handlers if getattr(handler, "_hse_diagnostic_handler", False)]
        self.assertEqual(diagnostic_logger.getEffectiveLevel(), logging.INFO)
        self.assertFalse(diagnostic_logger.propagate)
        self.assertEqual(len(diagnostic_handlers), 1)
        diagnostic_handler = diagnostic_handlers[0]
        original_stream = diagnostic_handler.stream
        captured_stream = io.StringIO()
        diagnostic_handler.setStream(captured_stream)
        try:
            results = self.client.portal.call(process_uncertain_frames)
        finally:
            diagnostic_handler.setStream(original_stream)
        diagnostic_output = captured_stream.getvalue()
        self.assertEqual(diagnostic_output.count("helmet_visibility_diagnostic="), 1)
        self.assertIn('"helmet_reason":"visibility_not_established"', diagnostic_output)
        self.assertIn('"mean_luminance":0.0', diagnostic_output)
        self.assertIn('"contrast_stddev":0.0', diagnostic_output)
        for result in results:
            worker = result["compliance"]["workers"][0]
            self.assertEqual(worker["items"]["helmet"]["state"], "unknown")
            self.assertEqual(worker["state"], "indeterminate")
            self.assertFalse(result["safety_events"])
            self.assertFalse(result["incidents"])

    def test_oversized_person_diagnostic_capture_is_gated_and_limited_to_one_per_session(self):
        import json
        import numpy as np

        service = self.app.state.monitoring
        boxes = [(0, 20, 1023, 710), (0, 20, 1024, 710), (0, 20, 1279, 710), (0, 20, 1279, 710)]

        class SequencedPersonDetector:
            image_size = 416

            def detect(self, _frame):
                bbox = boxes.pop(0) if boxes else (0, 20, 1279, 710)
                return [Detection(0, "person", 0.91, bbox)]

        class StablePersonTracker:
            def update(self, rows, _shape):
                return [row.with_track_id(31) for row in rows]

            def reset(self):
                return None

        service.set_vision_pipeline(SequencedPersonDetector(), StablePersonTracker())
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)

        async def process_session_frames():
            first_session = await service.start()
            await service.process_frame(frame, sequence=1)  # 79.9%: below the capture gate
            await service.process_frame(frame, sequence=2)  # 80.0%: first qualifying frame
            await service.process_frame(frame, sequence=3)  # qualifying, but same session
            await service.stop()
            second_session = await service.start()
            await service.process_frame(frame, sequence=1)  # new session may capture once
            return first_session.session_id, second_session.session_id

        first_session_id, second_session_id = self.client.portal.call(process_session_frames)
        output_dir = self.config.oversized_person_diagnostic_dir
        self.assertTrue(output_dir.is_relative_to(self.database.parent))
        self.assertEqual(len(list(output_dir.glob("*_source.png"))), 2)
        self.assertEqual(len(list(output_dir.glob("*_person_box.png"))), 2)
        metadata_files = sorted(output_dir.glob("*.json"))
        self.assertEqual(len(metadata_files), 2)
        metadata_by_session = {json.loads(path.read_text(encoding="utf-8"))["session_id"]: json.loads(path.read_text(encoding="utf-8")) for path in metadata_files}
        first_capture = metadata_by_session[first_session_id]
        second_capture = metadata_by_session[second_session_id]
        self.assertEqual(first_capture["sequence"], 2)
        self.assertEqual(first_capture["frame_width"], 1280)
        self.assertEqual(first_capture["frame_height"], 720)
        self.assertEqual(first_capture["person_bbox_xyxy_source_pixels"], [0.0, 20.0, 1024.0, 710.0])
        self.assertEqual(first_capture["track_id"], 31)
        self.assertEqual(first_capture["confidence"], 0.91)
        self.assertEqual(first_capture["person_width_fraction"], 0.8)
        self.assertEqual(second_capture["sequence"], 1)


class _NoopContext:
    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False


if __name__ == "__main__":
    unittest.main()
