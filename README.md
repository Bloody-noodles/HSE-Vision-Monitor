# Industrial HSE Vision Monitor

Industrial HSE Vision Monitor is a local-first computer-vision decision-support application for workplace safety monitoring. It helps an operator review people and selected personal protective equipment (PPE) visible in a browser camera feed, assess configured PPE requirements, and review safety incidents.

The system is a prototype. It is not certified, does not establish that PPE is worn correctly, and must not replace workplace procedures, qualified safety personnel, alarms, or statutory controls. A human operator must review uncertain results and make safety decisions.

## Features

- Browser-based webcam capture and live monitoring controls.
- Local YOLO11n object detection and person tracking.
- Per-person PPE association and configured compliance assessment, including indeterminate results when evidence is uncertain.
- Incident creation, persistence, acknowledgement, and resolution.
- Persistent local PPE and safety-zone configuration.
- SQLite data stored in a Docker named volume.
- Local HTTP API and WebSocket communication; cloud access is not required for the monitoring workflow.

### Supported model classes

The checkpoint source IDs follow this order:

| Source ID | Class |
|---:|---|
| 0 | Boots |
| 1 | Gloves |
| 2 | Goggles |
| 3 | Helmet |
| 4 | Mask |
| 5 | Person |
| 6 | Safety Vest |

The application uses its own canonical IDs and maps checkpoint classes by validated class name:

| Application ID | Canonical class name | Source class |
|---:|---|---|
| 0 | `person` | Person |
| 1 | `helmet` | Helmet |
| 2 | `safety_vest` | Safety Vest |
| 3 | `goggles` | Goggles |
| 4 | `gloves` | Gloves |
| 5 | `boots` | Boots |
| 6 | `mask` | Mask |

## Local-first architecture

The browser owns webcam capture. It sends bounded JPEG frame packets to the local FastAPI service over WebSocket. The backend decodes and validates frames, runs the configured YOLO11n checkpoint on CPU, tracks people, associates detected PPE, evaluates configured safety rules, and persists incidents/settings in SQLite. Detection, compliance, status, and incident updates return to the React dashboard. The backend container does not need direct webcam access.

```text
Browser camera â†’ React capture and JPEG encoding â†’ local WebSocket
  â†’ FastAPI validation and decode â†’ YOLO11n CPU inference â†’ person tracking
  â†’ PPE association and safety assessment â†’ SQLite incidents/settings
  â†’ WebSocket results â†’ dashboard
```

### Technology stack

- React, TypeScript, and Vite frontend
- Python and FastAPI backend
- Ultralytics YOLO11n checkpoint for detection
- ByteTrack for person tracking
- OpenCV for frame decoding and preprocessing
- SQLite for local incidents and configuration
- Docker Desktop and Docker Compose for the documented local deployment

## Dashboard sections

- **Overview:** current system status, latest worker/compliance information, open incidents, and recent incident activity.
- **Live Monitoring:** browser camera controls, live video, backend detection results, and current monitoring state.
- **Incidents:** filter and review persisted safety events, then acknowledge or resolve them.
- **Configuration:** set required PPE and configure safety zones. PPE requirements must be configured before the application can assess those requirements.

## Model provisioning

The active Compose deployment expects the HSE V2 checkpoint at the project root as `best_v2.pt`. It is intentionally excluded from Git. The trained HSE V2 checkpoint is maintained separately and is not included in this repository. Developers interested in running the complete application may contact the project developer to request access. Model access and use are subject to applicable licensing and distribution conditions. No automatic access or public download is offered.

Compose mounts the file read-only at `/app/best_v2.pt` and sets `HSE_MODEL_PATH=/app/best_v2.pt`. Place the exact file in the project root and verify its SHA-256 in PowerShell opened in that folder:

```powershell
Get-FileHash -LiteralPath .\best_v2.pt -Algorithm SHA256
```

Expected SHA-256:

```text
D7D4EE9F044331C4514B00D68DD61145B3367F5982465AF901AC148B0C3D96AD
```

The application loads `best_v2.pt` for normal Compose inference because `HSE_MODEL_PATH` points to `/app/best_v2.pt`. This is the only checkpoint required for a fresh Compose installation. Other checkpoint files are not used or mounted by the current Compose configuration. Do not rename, replace, or redistribute the required checkpoint.

## Prerequisites

- Windows 10/11 workstation with Docker Desktop installed and running in Linux-container mode.
- Docker Compose v2 available through Docker Desktop.
- The authorized `best_v2.pt` checkpoint in the project root, with the SHA-256 above.
- A browser with camera access and a webcam. The browser will ask for camera permission when monitoring starts.

Normal Docker use does not require Ubuntu, a local Python installation, or a manually installed frontend toolchain. This Compose configuration uses CPU inference; NVIDIA GPU acceleration and automatic provider selection are not implemented. On the target 8 GB RAM laptop, close other resource-heavy applications if needed.

## Start the application on Windows

Open PowerShell in the project root (for example, use **Open in Terminal** from File Explorer), verify the model, and confirm Docker Desktop is available:

```powershell
Get-FileHash -LiteralPath .\best_v2.pt -Algorithm SHA256
docker version
docker compose config --services
```

The hash must match the expected value above. Build and start the services:

```powershell
docker compose up --build -d
docker compose ps
```

Open the dashboard at [http://localhost:5173](http://localhost:5173). The backend API is at [http://localhost:8000](http://localhost:8000), and its health endpoint is [http://localhost:8000/api/health](http://localhost:8000/api/health).

Useful checks and logs:

```powershell
Invoke-RestMethod http://localhost:8000/api/health
docker compose logs --tail 100 backend frontend
```

The services bind to loopback. Do not expose them to a LAN or public network without a separate authentication and deployment security design. WebSocket Origin checks are not authentication; see [M7 frame transport and Origin policy](docs/architecture/M7_FRAME_TRANSPORT.md).

## Stop, restart, and persistent data

Stop the containers while preserving the SQLite database volume:

```powershell
docker compose down
```

Start them again without rebuilding:

```powershell
docker compose up -d
```

Restart the running services without removing the volume:

```powershell
docker compose restart
```

Incident and configuration data is stored in the `hse-data` named volume and persists across `docker compose down` and subsequent starts. Do not use `docker compose down -v` unless you intend to remove that volume and its database.

## Limitations and responsible use

- Inference runs on CPU only in the current application configuration. Processing rate depends on the host, scene, and workload; no fixed real-time performance is guaranteed.
- Object detections are not proof of correct PPE use. Occlusion, lighting, camera angle, object size, and model errors can produce missed, false, or uncertain detections.
- Person tracking uses temporary track IDs, not identity recognition. The application does not perform face recognition.
- PPE and zone decisions depend on operator configuration. An unconfigured PPE rule is not evidence of compliance.
- Incidents are decision-support records and require human review. Do not use the application as the sole safety control or for automated disciplinary decisions.
- The service is designed for a local workstation workflow. Multi-camera orchestration, headless camera capture, cloud management, remote inference, and GPU acceleration are not implemented.

## Privacy

The browser captures camera frames and sends them to the local backend for processing. The application is designed for local use; this does not by itself establish that every deployment or network is private. The backend persists configuration and incident records in SQLite. It can also save one source and annotated frame per monitoring session when it detects an unusually oversized Person box, for model diagnostics. Treat the data directory and Docker volume as sensitive, restrict access, follow applicable workplace notice/consent and retention rules, and inspect or remove diagnostic captures through the documented owner-controlled data process. No face recognition is performed.

## Testing and performance evidence

The latest local automated verification recorded **70 backend tests**, **35 frontend UI tests**, **4 frame-protocol tests**, a passing TypeScript check, and a passing production build. These checks exercise software behavior; they do not certify safety or establish field accuracy.

Live PPE detection and incident generation have previously been demonstrated with a physical webcam. That demonstration is not formal final acceptance. M8 close-out remains blocked on manual end-to-end acceptance of the latest deployed state and a current physical-camera performance measurement.

A controlled saved-frame CPU experiment on one existing image measured mean detector latency of **281 ms** with two PyTorch CPU threads and **317 ms** with three threads, with identical output signatures for repeated calls on that image. This is a narrow detector-only comparison, not a seven-class quality evaluation or webcam FPS result. A separate historical physical-camera Docker sample processed **0.61 frames per second** over 91 frames; it predates later frame-preview and model/runtime changes and must not be read as current performance. CPU inference remains the principal responsiveness limitation, and current loaded-frame performance has not been remeasured after the latest changes.

## Interim public-source release status

This branch publishes the HSE application source for review. It is an interim source release; no project-wide open-source licence is granted by this branch. The branch history retains the earlier portfolio commit, which included an MIT `LICENSE`, but that file is removed from this branch's current tree and is not offered as the licence for this interim release.

The trained `best_v2.pt` checkpoint and all other model weights are intentionally excluded and are not publicly downloadable. Developers interested in testing the checkpoint may contact the project developer through the GitHub repository. Any access is subject to separate permission and applicable terms.

Licensing clarification concerning the Ultralytics integration is pending. This publication does not claim that the integration, model, datasets, or third-party dependencies are cleared for redistribution or use. Their respective rights and obligations remain separate and unresolved.
## Further documentation

- [System architecture](SYSTEM_ARCHITECTURE.md)
- [Local-first, cloud-optional architecture](docs/architecture/LOCAL_FIRST_CLOUD_OPTIONAL_ARCHITECTURE.md)
- [WebSocket frame transport and Origin policy](docs/architecture/M7_FRAME_TRANSPORT.md)

