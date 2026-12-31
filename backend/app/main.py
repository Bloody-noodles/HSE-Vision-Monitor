"""FastAPI application factory and M6 local backend contracts."""

import asyncio
from contextlib import asynccontextmanager
import json
import logging
import os
import time
from collections import deque
from typing import Any

from fastapi import FastAPI, HTTPException, Query, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import ValidationError

from backend.app.api.schemas import CameraStartRequest, IncidentNoteRequest, PPEConfigRequest, WebSocketEnvelope, ZoneRequest
from backend.app.api.frame_transport import MAX_PACKET_BYTES, InvalidFramePacket, decode_jpeg, parse_frame_packet
from backend.app.core.config import AppConfig
from backend.app.database.repository import IncidentNotFound, InvalidIncidentTransition, SQLiteRepository
from backend.app.safety.zones import SafetyZone
from backend.app.services.monitoring_service import MonitoringService
from backend.app.websocket.hub import EventHub


logger = logging.getLogger(__name__)
PROFILE_FRAMES = os.getenv("HSE_PROFILE_FRAMES", "0").strip().lower() in {"1", "true", "yes", "on"}
ALLOWED_WEBSOCKET_ORIGINS = frozenset({
    "http://127.0.0.1:5173",
    "http://localhost:5173",
})
if PROFILE_FRAMES:
    logger.setLevel(logging.INFO)


def create_app(config: AppConfig | None = None) -> FastAPI:
    settings = config or AppConfig.from_environment()
    repository = SQLiteRepository(settings.database_path)
    hub = EventHub(settings.websocket_queue_size)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        startup_started_ns = time.perf_counter_ns()
        await asyncio.to_thread(repository.initialize)
        stored_ppe = await asyncio.to_thread(repository.get_setting, "required_ppe")
        if stored_ppe is None:
            await asyncio.to_thread(repository.set_setting, "required_ppe", sorted(settings.required_ppe))
            stored_ppe = sorted(settings.required_ppe)
        zones = [
            SafetyZone(row["zone_id"], row["name"], tuple(tuple(point) for point in row["polygon"]), row["enabled"], row["severity"], row["description"])
            for row in await asyncio.to_thread(repository.list_zones)
        ]
        detector = tracker = None
        if settings.enable_inference:
            from backend.app.vision.detector import YoloDetector
            from backend.app.vision.tracker import ByteTrackAdapter

            model_started_ns = time.perf_counter_ns()
            detector = YoloDetector(settings.model_path, image_size=settings.inference_image_size, device="cpu")
            model_initialization_ms = (time.perf_counter_ns() - model_started_ns) / 1_000_000
            warmup_started_ns = time.perf_counter_ns()
            effective_cpu_threads = detector.warmup()
            if PROFILE_FRAMES:
                print("hse_startup_profile " + json.dumps({"model_initialization_ms": model_initialization_ms, "model_warmup_ms": (time.perf_counter_ns() - warmup_started_ns) / 1_000_000, "effective_cpu_threads": effective_cpu_threads, "image_size": settings.inference_image_size, "device": "cpu"}, separators=(",", ":")), flush=True)
            tracker = ByteTrackAdapter.from_ultralytics()
        app.state.monitoring = MonitoringService(
            repository,
            hub,
            settings.camera_id,
            stored_ppe,
            zones,
            detector=detector,
            tracker=tracker,
            oversized_person_diagnostic_dir=settings.oversized_person_diagnostic_dir,
        )
        if PROFILE_FRAMES:
            print("hse_startup_profile " + json.dumps({"backend_ready_ms": (time.perf_counter_ns() - startup_started_ns) / 1_000_000, "inference_configured": detector is not None}, separators=(",", ":")), flush=True)
        yield
        if app.state.monitoring.session.running:
            await app.state.monitoring.stop()

    application = FastAPI(title="Industrial HSE Vision Monitor API", version="1.0.0", lifespan=lifespan)
    application.add_middleware(
        CORSMiddleware,
        allow_origins=["http://127.0.0.1:5173", "http://localhost:5173"],
        allow_credentials=False,
        allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],
        allow_headers=["Content-Type"],
    )
    application.state.config = settings
    application.state.repository = repository
    application.state.event_hub = hub

    @application.exception_handler(IncidentNotFound)
    async def incident_not_found(_request, exc: IncidentNotFound):
        return JSONResponse(status_code=404, content={"detail": f"incident {exc.args[0]} not found"})

    @application.exception_handler(InvalidIncidentTransition)
    async def invalid_transition(_request, exc: InvalidIncidentTransition):
        return JSONResponse(status_code=409, content={"detail": str(exc)})

    @application.get("/api/health")
    async def health() -> dict:
        try:
            database_ok = await asyncio.to_thread(repository.check)
        except Exception:
            logger.exception("database health check failed")
            database_ok = False
        monitoring = getattr(application.state, "monitoring", None)
        vision = "configured" if monitoring is not None and monitoring.inference_configured else "not_loaded"
        return {"status": "ok" if database_ok else "degraded", "database": "ok" if database_ok else "unavailable", "vision": vision}

    @application.get("/api/status")
    async def system_status() -> dict:
        monitoring: MonitoringService = application.state.monitoring
        return {
            "backend": "ok",
            "camera": monitoring.camera_status(),
            "websocket_clients": hub.subscriber_count,
            "ppe_monitoring": {"active": bool(monitoring.required_ppe), "required_classes": sorted(monitoring.required_ppe)},
            "zone_monitoring": {"active": any(zone.enabled for zone in monitoring.zones), "configured_zones": len(monitoring.zones)},
            "inference": {"configured": monitoring.inference_configured, "model": "YOLO11n local checkpoint", "device": "cpu"},
        }

    @application.get("/api/camera/status")
    async def camera_status() -> dict:
        return application.state.monitoring.camera_status()

    @application.post("/api/camera/start")
    async def camera_start(body: CameraStartRequest) -> dict:
        session = await application.state.monitoring.start(body.source)
        return application.state.monitoring.camera_status() | {"session_id": session.session_id}

    @application.post("/api/camera/stop")
    async def camera_stop() -> dict:
        await application.state.monitoring.stop()
        return application.state.monitoring.camera_status()

    @application.get("/api/incidents")
    def list_incidents(
        status: str | None = Query(default=None, pattern="^(outstanding|pending_review|acknowledged|resolved|false_alarm)$"),
        event_type: str | None = Query(default=None, min_length=1, max_length=80),
        severity: str | None = Query(default=None, pattern="^(amber|red|critical)$"),
        track_id: int | None = Query(default=None, ge=1),
        limit: int = Query(default=50, ge=1, le=200),
        offset: int = Query(default=0, ge=0),
    ) -> dict:
        return repository.list_incidents(status=status, event_type=event_type, severity=severity, track_id=track_id, limit=limit, offset=offset)

    @application.delete("/api/incidents/resolved")
    def delete_resolved_incidents() -> dict:
        return {"deleted_count": repository.delete_resolved_incidents()}

    @application.get("/api/incidents/{incident_id}")
    def get_incident(incident_id: str) -> dict:
        return repository.get_incident(incident_id)

    @application.post("/api/incidents/{incident_id}/acknowledge")
    def acknowledge_incident(incident_id: str, body: IncidentNoteRequest) -> dict:
        return repository.acknowledge(incident_id, body.note)

    @application.post("/api/incidents/{incident_id}/resolve")
    def resolve_incident(incident_id: str, body: IncidentNoteRequest) -> dict:
        return repository.resolve(incident_id, body.note)

    @application.get("/api/statistics")
    def statistics() -> dict:
        return repository.statistics()

    @application.get("/api/zones")
    def list_zones() -> dict:
        zones = repository.list_zones()
        return {"items": zones, "configured": len(zones), "active": any(zone["enabled"] for zone in zones)}

    @application.post("/api/zones")
    async def upsert_zone(body: ZoneRequest) -> dict:
        monitoring: MonitoringService = application.state.monitoring
        if monitoring.session.running:
            raise HTTPException(status_code=409, detail="stop monitoring before changing zone configuration")
        zone = body.model_dump()
        saved = await asyncio.to_thread(repository.save_zone, zone)
        rows = await asyncio.to_thread(repository.list_zones)
        zones = [SafetyZone(row["zone_id"], row["name"], tuple(tuple(point) for point in row["polygon"]), row["enabled"], row["severity"], row["description"]) for row in rows]
        monitoring.set_zones(zones)
        return saved

    @application.delete("/api/zones/{zone_id}")
    async def delete_zone(zone_id: str) -> dict:
        monitoring: MonitoringService = application.state.monitoring
        if monitoring.session.running:
            raise HTTPException(status_code=409, detail="stop monitoring before changing zone configuration")
        deleted = await asyncio.to_thread(repository.delete_zone, zone_id)
        if not deleted:
            raise HTTPException(status_code=404, detail=f"zone {zone_id} not found")
        rows = await asyncio.to_thread(repository.list_zones)
        zones = [SafetyZone(row["zone_id"], row["name"], tuple(tuple(point) for point in row["polygon"]), row["enabled"], row["severity"], row["description"]) for row in rows]
        monitoring.set_zones(zones)
        return {"deleted": zone_id}

    @application.get("/api/config")
    async def get_configuration() -> dict:
        monitoring: MonitoringService = application.state.monitoring
        return {
            "ppe": {"active": bool(monitoring.required_ppe), "required_classes": sorted(monitoring.required_ppe)},
            "zones": {"active": any(zone.enabled for zone in monitoring.zones), "items": [
                {"zone_id": zone.zone_id, "name": zone.name, "enabled": zone.enabled, "severity": zone.severity}
                for zone in monitoring.zones
            ]},
        }

    @application.put("/api/config/ppe")
    async def configure_ppe(body: PPEConfigRequest) -> dict:
        monitoring: MonitoringService = application.state.monitoring
        if monitoring.session.running:
            raise HTTPException(status_code=409, detail="stop monitoring before changing PPE requirements")
        await asyncio.to_thread(repository.set_setting, "required_ppe", body.required_classes)
        monitoring.set_requirements(body.required_classes)
        return {"active": bool(monitoring.required_ppe), "required_classes": sorted(monitoring.required_ppe)}

    @application.websocket("/ws/monitor")
    async def monitor_socket(websocket: WebSocket) -> None:
        # Browser clients must identify as one of the local frontend origins.
        # Missing Origin is rejected deliberately; non-browser clients must
        # provide an allowed Origin until a separate authentication policy exists.
        if websocket.headers.get("origin") not in ALLOWED_WEBSOCKET_ORIGINS:
            await websocket.close(code=1008, reason="Origin not allowed")
            return
        await websocket.accept()
        subscriber = await hub.subscribe()
        await websocket.send_json({"type": "status", "version": 1, "payload": application.state.monitoring.camera_status()})

        async def send_events() -> None:
            while True:
                message = await subscriber.queue.get()
                send_started_ns = time.perf_counter_ns() if PROFILE_FRAMES else 0
                await websocket.send_json(message)
                if PROFILE_FRAMES and message.get("type") in {"detections", "compliance", "safety_event", "incident"}:
                    print("hse_ws_event_send_profile " + json.dumps({"type": message.get("type"), "sequence": message.get("payload", {}).get("sequence"), "send_ms": (time.perf_counter_ns() - send_started_ns) / 1_000_000}, separators=(",", ":")), flush=True)

        sender = asyncio.create_task(send_events())
        capture_attached = False
        attached_ns = None
        first_profiled_frame = True
        previous_frame_received_ns = None
        recent_frame_intervals = deque(maxlen=20)
        previous_frame_sequence = None
        try:
            while True:
                message = await websocket.receive()
                if message.get("type") == "websocket.disconnect":
                    break
                binary = message.get("bytes")
                raw = message.get("text")
                if binary is not None:
                    received_ns = time.perf_counter_ns() if PROFILE_FRAMES else 0
                    if len(binary) > MAX_PACKET_BYTES:
                        await websocket.send_json({"type": "error", "version": 1, "payload": {"code": "frame_too_large", "detail": "frame exceeds protocol limit"}})
                        continue
                    if not capture_attached:
                        await websocket.send_json({"type": "error", "version": 1, "payload": {"code": "camera_not_attached", "detail": "attach an active camera session first"}})
                        continue
                    try:
                        parse_started_ns = time.perf_counter_ns() if PROFILE_FRAMES else 0
                        packet = parse_frame_packet(binary)
                        profile = {"sequence": packet.sequence, "packet_bytes": len(binary)} if PROFILE_FRAMES else None
                        if PROFILE_FRAMES:
                            profile["packet_parse_ms"] = (time.perf_counter_ns() - parse_started_ns) / 1_000_000
                            if previous_frame_received_ns is not None:
                                interval_ms = (received_ns - previous_frame_received_ns) / 1_000_000
                                recent_frame_intervals.append(interval_ms)
                                profile["backend_frame_interval_ms"] = interval_ms
                                profile["backend_fps_rolling"] = (1000 * len(recent_frame_intervals) / sum(recent_frame_intervals)) if sum(recent_frame_intervals) else 0
                            if previous_frame_sequence is not None:
                                profile["sequence_gap"] = max(0, packet.sequence - previous_frame_sequence - 1)
                            previous_frame_received_ns = received_ns
                            previous_frame_sequence = packet.sequence
                        await application.state.monitoring.accept_frame_sequence(packet.session_id, packet.sequence)
                        decode_started_ns = time.perf_counter_ns() if PROFILE_FRAMES else 0
                        frame = await asyncio.to_thread(decode_jpeg, packet)
                        if PROFILE_FRAMES:
                            profile["jpeg_decode_ms"] = (time.perf_counter_ns() - decode_started_ns) / 1_000_000
                        result = await application.state.monitoring.process_frame(frame, sequence=packet.sequence, profile=profile)
                        frame_result = {"type": "frame_result", "version": 1, "payload": {"session_id": packet.session_id, "sequence": packet.sequence, "status": "processed", "processed_at": result["timestamp"]}}
                        send_started_ns = time.perf_counter_ns() if PROFILE_FRAMES else 0
                        await websocket.send_json(frame_result)
                        if PROFILE_FRAMES:
                            profile["frame_result_serialize_and_send_ms"] = (time.perf_counter_ns() - send_started_ns) / 1_000_000
                            profile["backend_receive_to_result_ms"] = (time.perf_counter_ns() - received_ns) / 1_000_000
                            profile["first_frame_after_attach"] = first_profiled_frame
                            if attached_ns is not None:
                                profile["attach_to_frame_result_ms"] = (time.perf_counter_ns() - attached_ns) / 1_000_000
                            first_profiled_frame = False
                            print("hse_frame_profile " + json.dumps(profile, separators=(",", ":")), flush=True)
                    except InvalidFramePacket as exc:
                        await websocket.send_json({"type": "error", "version": 1, "payload": {"code": "invalid_frame", "detail": str(exc)}})
                    except ValueError as exc:
                        await websocket.send_json({"type": "error", "version": 1, "payload": {"code": "stale_or_invalid_frame", "detail": str(exc)}})
                    except RuntimeError as exc:
                        await websocket.send_json({"type": "error", "version": 1, "payload": {"code": "inference_unavailable", "detail": str(exc)}})
                    except Exception:
                        logger.exception("browser frame processing failed")
                        await websocket.send_json({"type": "error", "version": 1, "payload": {"code": "frame_processing_failed", "detail": "frame could not be processed"}})
                    continue
                if raw is None:
                    continue
                if len(raw.encode("utf-8")) > settings.max_websocket_message_bytes:
                    await websocket.send_json({"type": "error", "version": 1, "payload": {"code": "message_too_large", "detail": "message exceeds configured limit"}})
                    continue
                try:
                    decoded: Any = json.loads(raw)
                    envelope = WebSocketEnvelope.model_validate(decoded)
                except (json.JSONDecodeError, ValidationError, TypeError) as exc:
                    await websocket.send_json({"type": "error", "version": 1, "payload": {"code": "invalid_message", "detail": str(exc)[:300]}})
                    continue
                if envelope.type == "ping":
                    await websocket.send_json({"type": "pong", "version": 1, "payload": envelope.payload})
                elif envelope.type == "attach_camera":
                    if capture_attached:
                        await websocket.send_json({"type": "error", "version": 1, "payload": {"code": "already_attached", "detail": "this socket already has a camera session"}})
                        continue
                    session_id = envelope.payload.get("session_id")
                    if not isinstance(session_id, str):
                        await websocket.send_json({"type": "error", "version": 1, "payload": {"code": "invalid_session", "detail": "session_id is required"}})
                        continue
                    try:
                        await application.state.monitoring.attach_capture(session_id)
                        capture_attached = True
                        attached_ns = time.perf_counter_ns() if PROFILE_FRAMES else None
                        await websocket.send_json({"type": "camera_attached", "version": 1, "payload": application.state.monitoring.camera_status()})
                    except ValueError as exc:
                        await websocket.send_json({"type": "error", "version": 1, "payload": {"code": "invalid_session", "detail": str(exc)}})
                    except RuntimeError as exc:
                        monitoring = application.state.monitoring
                        code = "camera_unavailable" if monitoring.inference_configured else "inference_unavailable"
                        await websocket.send_json({"type": "error", "version": 1, "payload": {"code": code, "detail": str(exc)}})
                else:
                    await websocket.send_json({"type": "error", "version": 1, "payload": {"code": "unsupported_message", "detail": "unsupported client message"}})
        except WebSocketDisconnect:
            pass
        except Exception:
            logger.exception("monitor WebSocket failed")
        finally:
            sender.cancel()
            await hub.unsubscribe(subscriber)
            if capture_attached:
                await application.state.monitoring.detach_capture()
            try:
                await sender
            except (asyncio.CancelledError, Exception):
                pass

    return application


app = create_app()
