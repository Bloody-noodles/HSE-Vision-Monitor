# System Architecture

## Status

The current product direction is **local-first, cloud-optional**. The user has reported successful physical browser-camera, backend and YOLO dashboard validation. This status records that report; it does not indicate that services are running now or that the test was repeated during this documentation change.

The implemented local path uses browser camera capture, bounded JPEG WebSocket transport, FastAPI, the existing YOLO11n checkpoint on CPU, person-only ByteTrack, local PPE association and safety evaluation, SQLite, and a React dashboard. Docker Compose provides a local containerized deployment option. The application has no cloud runtime dependency.

The target architecture, deployment models, component boundaries, future GPU/cloud options, risks and decisions are documented in [Local-First, Cloud-Optional Architecture](docs/architecture/LOCAL_FIRST_CLOUD_OPTIONAL_ARCHITECTURE.md). That document distinguishes implemented capabilities from proposed future work. The master plan remains authoritative for existing scope and safety decisions.

## Implemented data flow

```text
Browser camera (React / getUserMedia)
  -> rate-limited JPEG encoding
  -> bounded binary packets over local WebSocket
  -> FastAPI validation and OpenCV decoding
  -> local YOLO11n detector (CPU)
  -> ByteTrack (Person only)
  -> canonical detections and temporary track IDs
  -> local PPE/person association and safety assessment
  -> SQLite incident lifecycle and settings
  -> WebSocket detection, compliance, status and safety events
  -> React dashboard
```

The browser owns camera capture. The backend does not need direct webcam access. The M7 protocol and its limits are recorded in [M7 Frame Transport](docs/architecture/M7_FRAME_TRANSPORT.md). Model class names are validated and mapped by name to stable application class IDs; keep that mapping unchanged unless a separately approved model/taxonomy change requires otherwise.

## Component boundaries

- `backend/app/vision/`: frame preprocessing, detector adapter and tracker. Detector output is normalized before downstream use.
- `backend/app/safety/`: PPE association, compliance/indeterminate state, configured zones and temporal event handling. It does not load the model or camera.
- `backend/app/services/monitoring_service.py`: serializes the M4/M5 processing path and publishes results.
- `backend/app/database/`: local SQLite persistence and incident lifecycle.
- `backend/app/api/` and `backend/app/websocket/`: local HTTP contracts, frame ingress and event delivery.
- `frontend/`: browser capture, dashboard, incident/configuration views and status reporting.
- `compose.yaml`: local CPU-oriented deployment, persistent SQLite volume and health checks.

Current Compose settings use the HSE v2 checkpoint `best_v2.pt` as the sole model mount, read-only at `/app/best_v2.pt`, with `HSE_MODEL_PATH=/app/best_v2.pt`. They configure CPU inference at image size 416, a two-CPU/3-GiB backend limit, and a persistent `hse-data` volume. A fresh Compose setup requires only `best_v2.pt` at the documented host path. These are deployment settings rather than performance guarantees. The current implementation does not include GPU selection, hardware discovery, multi-camera orchestration, cloud sync, cloud management, or remote inference.

## Runtime and safety boundaries

- Cloud access is not required for capture, inference, safety assessment, local events or incident persistence.
- Raw camera frames are transported for live processing; the current ingress does not write JPEG frames to disk.
- Track IDs are temporary session identifiers, not worker identities.
- PPE requirements and zones must be explicitly configured. Unconfigured rules are not evidence of compliance.
- Inference unavailable, camera disconnected, stale output and a current frame with zero detections are distinct states.
- The system is decision support, not a certified safety system or substitute for qualified personnel and statutory controls.
- The service is intended for loopback in the current deployment. The WebSocket endpoint accepts the two local frontend origins and rejects missing or other origins; this is not authentication. HTTP APIs do not provide user authentication. Do not expose either service to an untrusted LAN or the internet.

## Related architecture documentation

- [Frame transport contract and WebSocket Origin policy](docs/architecture/M7_FRAME_TRANSPORT.md)
- [Local-first, cloud-optional architecture](docs/architecture/LOCAL_FIRST_CLOUD_OPTIONAL_ARCHITECTURE.md)

