# Local-First, Cloud-Optional Architecture

## Purpose and status

This document records the product direction for Industrial HSE Vision Monitor. The local monitoring path remains authoritative for immediate safety monitoring. Optional cloud capabilities may support management and reporting, but loss of cloud connectivity must not stop local camera processing, PPE assessment, local alerts, or incident persistence.

This is an architecture direction, not an implementation change. It does not add cloud services, dependencies, inference providers, or safety behavior. Existing capabilities below are based on the project source and documentation; proposed capabilities are explicitly marked.

The project remains a decision-support prototype. It does not replace certified safety systems, trained safety personnel, or statutory processes.

## Architecture overview

```text
Browser camera capture (implemented)
  -> bounded JPEG frames over local WebSocket (implemented)
  -> local FastAPI service
       -> local YOLO11n detector (CPU path implemented)
       -> person tracking (ByteTrack; implemented)
       -> PPE association and safety rules (implemented)
       -> SQLite incidents and settings (implemented)
       -> local WebSocket summaries/events (implemented)
  -> browser dashboard (implemented)

Optional future connection, when explicitly configured:
  local monitoring node <-> cloud management/reporting services
  optional remote inference endpoint for selected, privacy-reviewed use cases
```

The core data path is local to the workstation or on-premises node. The browser currently captures camera frames and sends them to the local FastAPI backend. The backend performs inference and safety evaluation. Cloud access is not part of the current request path.

### Implemented today

- React dashboard requests browser camera access and sends bounded JPEG frames to the FastAPI `/ws/monitor` endpoint. The documented protocol uses one in-flight frame, sequence checks, a bounded payload and reconnect handling.
- FastAPI validates and decodes frames, then invokes the existing monitoring service.
- The HSE v2 YOLO11n checkpoint is loaded locally when inference is enabled. Current Compose enables CPU inference, mounts only `best_v2.pt` read-only at `/app/best_v2.pt`, and sets `HSE_MODEL_PATH=/app/best_v2.pt`, with CPU and memory limits. A fresh Compose setup requires only the V2 checkpoint at its documented host path.
- The detector maps checkpoint names to the stable application taxonomy by validated class name. This mapping and the YOLO11n checkpoint are retained.
- ByteTrack tracks people only. PPE/person association, configurable PPE requirements, configured zone logic, indeterminate results, temporal confirmation and event transitions run locally.
- SQLite stores local settings and incident lifecycle data. The Compose configuration persists it in a named volume.
- Local HTTP and WebSocket APIs provide status, camera-session control, detections, compliance, safety events and incidents. The browser dashboard displays actual backend results.
- Current deployment supports a local Windows development workflow and a Docker Compose option. The Compose ports are bound to loopback by default.

### Proposed, not implemented

- Automatic hardware discovery and provider selection.
- NVIDIA GPU inference support and transparent GPU-to-CPU fallback.
- Headless/on-prem camera acquisition independent of a browser.
- Multi-camera orchestration and per-camera resource scheduling.
- Cloud identity, fleet management, configuration distribution, incident/report synchronization, or remote inference.
- Durable offline cloud-sync queues, cloud storage, remote alert delivery, or cloud policy services.

These are possible future extensions. They must be separately designed, validated and approved before implementation.

## Component responsibilities and boundaries

| Component | Responsibility | Boundary and current status |
|---|---|---|
| Browser dashboard and camera | Operator controls, camera permission, frame capture/encoding, display of backend results, incident review and local configuration UI | Implemented. Camera capture currently depends on an active browser and its permission. It does not run as a headless edge service. |
| Local frame/API boundary | Validate session, frame sequence, dimensions and encoded payload; expose local status and incident APIs | Implemented in FastAPI and `/ws/monitor`. Existing protocol should remain stable unless a documented versioned change is required. |
| Inference adapter | Load the existing checkpoint and translate results to canonical application detections | Existing local CPU path implemented. Class-name mapping is authoritative. GPU/provider abstraction and hardware discovery are future work. |
| Tracking and safety engine | Person-only tracking, PPE association, configured requirements/zones, compliant/non-compliant/indeterminate states and event debouncing | Implemented locally. Keep model perception separate from safety interpretation. Cloud must not be required to establish the local state. |
| Local incident and settings store | Persist incidents, lifecycle transitions, PPE configuration and zones | SQLite implemented. Compose persists the database in a local Docker volume. It is not a distributed multi-node database. |
| Local event delivery | Deliver status, detection, compliance, safety and incident updates to connected dashboard clients | WebSocket hub implemented with bounded client queues. This is local application delivery, not cloud event infrastructure. |
| Optional cloud management/reporting | Potential central inventory, aggregated reports, reviewed configuration distribution and fleet health | Not implemented. It must not become a dependency for local inference, rule evaluation, immediate alerts or SQLite writes. |
| Optional remote inference | Potential hosted inference for selected workloads | Not implemented. Requires explicit enablement, privacy/legal review, latency and outage analysis, cost model, data minimization and a local fallback or clear unavailable state. |

## Local versus cloud responsibilities

| Capability | Local monitoring node | Optional cloud service |
|---|---|---|
| Camera frames and immediate monitoring | Capture or receive frames; run inference and tracking; evaluate local safety rules | No role required. Remote inference is a separately approved opt-in path only. |
| PPE policy and safety assessment | Keep an active local configuration and make the real-time compliant, non-compliant or indeterminate assessment | May propose or distribute versioned policy in a future release; local activation and validation remain explicit. |
| Alerts and incident creation | Generate local events, persist lifecycle and show them on the dashboard | May receive selected incident metadata later for reporting; must not be required to create or acknowledge a local incident. |
| Connectivity outage | Continue local monitoring and persistence; expose local system state | Cloud functions may be unavailable. Future sync must reconcile after recovery without blocking local work. |
| Footage and privacy | Keep raw frames local by default; do not write JPEG ingress to disk unless a separately approved evidence feature defines retention | No footage upload by default. Any upload requires explicit configuration, purpose, access controls, retention and consent/legal review. |
| Fleet reporting | Provide local status and incident history | Potential aggregation and reporting across sites, subject to minimization and access controls. |
| Identity and access | Local operator access for the current single-machine workflow | Future central identity may govern administration, but should not become a requirement to use a disconnected local node. |

### Cloud outage and recovery requirements

These are requirements for future cloud integration, not current sync behavior:

1. Loss of internet or cloud availability must not interrupt local capture, inference, safety assessment, alert presentation, or SQLite incident persistence.
2. Cloud-facing work must be asynchronous and bounded so network calls cannot block the frame-processing path.
3. If incident synchronization is later added, use a durable local outbox, idempotent event identifiers, retry limits/backoff, explicit delivery state, and documented conflict rules. Do not infer that such an outbox exists today.
4. Configuration changes from cloud must be versioned and auditable. A local operator must know which policy is active; uncertain or invalid configuration must not silently become proof of compliance.
5. Cloud reconnection must not replay old camera frames as live monitoring. Delayed reporting data must retain its original timestamps and delivery state.

## Hardware, inference providers and performance

### Current state

The currently configured container deployment uses CPU inference with the existing YOLO11n checkpoint, `imgsz=416`, and two CPU threads through environment limits. The backend is capped at two CPUs and 3 GiB in Compose; the frontend container has a smaller separate limit. These are current deployment settings, not general performance guarantees. The laptop target is an Intel i5-3537U with 8 GB RAM and no NVIDIA GPU.

### Future provider-selection requirements

If GPU support is introduced, keep provider choice inside the inference boundary and preserve the detector's canonical output schema. A future provider selector should:

- Detect supported hardware and runtime availability without making the application depend on a GPU.
- Select CPU when no supported accelerator exists. NVIDIA GPU use must require compatible host driver and container runtime support; do not assume that a Docker container can access a GPU merely because one exists on the host.
- Prefer an explicit, inspectable provider status. Any automatic selection policy must be documented and operator-visible.
- Fall back to CPU only after a GPU initialization/runtime failure that is safe to recover from. Report the failure and selected fallback; never report inference as ready before a provider and model are actually initialized.
- Keep model weights, class mapping, confidence/NMS behavior and safety semantics independent of provider selection. Provider comparisons must use the same checkpoint and recorded inference settings.
- Make the no-provider/model-failure state visibly unavailable or indeterminate rather than presenting stale results or compliance as current.

### Performance monitoring requirements

For each monitoring stream, expose or log bounded, privacy-conscious operational measurements: capture and processing timestamps, frames received/processed/dropped, end-to-end age of the latest result, inference latency, effective FPS, reconnect/error counts, CPU/RAM use, and GPU utilization/memory when applicable. Use these to distinguish capture, network, inference and rendering delay. Prefer dropping stale frames over growing queues. Measurements must not include raw footage unless a separately approved diagnostic capture requires it.

Multi-camera capacity must be measured on target hardware. Do not extrapolate single-camera FPS linearly. Per-camera inference scheduling, admission limits, memory budgeting and failure isolation are future design decisions, not current capabilities.

## Deployment models

### 1. Windows desktop/workstation

**Target:** one operator and one local camera, with the browser and backend on the same workstation.

- Use the current browser camera capture and local FastAPI service. The browser requests camera permission; the backend does not need direct OpenCV webcam access.
- Run the existing Python/Vite workflow or the Docker Compose option. Docker binds ports to loopback by default; this is the preferred boundary for a single-machine setup.
- Keep inference on CPU for the target laptop. Use the privately provisioned `best_v2.pt` locally; no model download or cloud call is required by the application.
- Keep SQLite on local persistent storage. Protect database files and any future backup as operational data.
- Browser closure, permission revocation, host sleep or stopping the local services interrupts capture. Show the camera and inference status separately.

**Status:** current workflow and Docker Compose configuration exist; the user has reported successful physical browser-camera and YOLO dashboard validation. This document does not claim that services are running now.

### 2. On-premises or edge deployment

**Target:** a local node near one or more cameras, able to operate when the WAN is unavailable.

- Keep inference, tracking, PPE association, safety evaluation, immediate events and incident persistence on the site network.
- The present browser-to-backend transport can serve a browser-attended camera session. Headless capture, direct IP-camera adapters, multi-camera orchestration and service supervision are not established by that transport and would need a separate, tested extension.
- A CPU-only node is a supported direction. An NVIDIA option is future work and depends on host/container driver compatibility and measured benefit.
- Provide local operator access; LAN exposure would require authentication, transport security, origin policy, firewalling and a threat review before deployment. The current WebSocket enforces the two documented local frontend origins, rejects absent origins, and is not authenticated. HTTP APIs do not provide user authentication.
- Maintain a durable local database and explicit backup/retention procedure. SQLite is appropriate for the current small, single-node scope; multi-node concurrent writes are outside its current design.

**Status:** Dockerized local service is available as a starting point; managed edge operation, camera-server ingestion and multi-camera scale are proposed.

### 3. Cloud-managed deployment

**Target:** centrally manage a fleet of local nodes and aggregate selected operational information while sites keep monitoring locally.

- Local nodes remain responsible for live monitoring, local rules, alerts and persistence.
- A future cloud control plane could manage node inventory, health, approved versioned configuration and aggregated reports.
- Cloud reporting should send only the minimum approved metadata. Video transfer must be off by default and separately controlled.
- Local operation must continue during WAN or cloud outages. A future sync mechanism needs durable buffering, idempotency, retention and conflict handling.
- Remote inference is optional and should be limited to justified workloads. Evaluate transfer latency, egress and inference cost, privacy, service availability, and local fallback before offering it.

**Status:** proposed only. No cloud services, cloud identity, node registration, reporting pipeline or remote inference endpoint is implemented.

## Security, privacy and operating cost

- **Network boundary:** current Compose publishes HTTP and WebSocket endpoints on host loopback. Do not expose them to a LAN, reverse proxy or public network without authentication, TLS, origin controls, access logging, rate/size limits and a reviewed threat model.
- **Secrets:** future cloud credentials must be injected through an approved secret mechanism, kept out of source control and excluded from logs. No cloud credentials are needed for the current local path.
- **Data minimization:** keep camera frames local by default. Use temporary track IDs only; do not add face recognition, worker identity, profiling or cross-session identity linkage.
- **Retention:** define local incident/database retention and backup access before broader deployment. Future cloud records should be minimized and have explicit retention/deletion rules.
- **Outage behavior:** distinguish unavailable inference, disconnected camera, stale results and empty detection frames. Never display old detections as current.
- **Cloud costs:** remote inference can add per-frame compute, network egress and availability costs. Continuous video storage and transfer can dominate spend. Prefer local inference and metadata-only reporting where sufficient; set explicit sampling, retention and budget controls before remote processing.
- **Hardware:** CPU and RAM are constrained. Keep provider libraries optional where feasible, avoid loading duplicate model copies, and cap concurrency based on measurements.

## Retained components and likely adaptations

| Existing component | Direction |
|---|---|
| Browser camera and bounded JPEG/WebSocket protocol | Retain for workstation use. If multiple/headless camera sources are required, add a separately versioned source adapter without changing the local inference/safety contract. |
| `MonitoringService` and M4/M5 boundaries | Retain as the local processing boundary. Any cloud reporting should subscribe to explicit events outside synchronous frame inference. |
| YOLO detector, validated name mapping and canonical detection schema | Retain. Add GPU support only behind the adapter and verify exact parity; do not create provider-specific class semantics. |
| ByteTrack and PPE/safety engine | Retain local evaluation. Multi-camera support would require isolated tracker and safety state per stream. |
| SQLite repository | Retain for a single local node. If future volume or multi-node writes exceed measured limits, assess a migration separately; do not assume a shared SQLite file is safe across nodes. |
| HTTP/WebSocket API | Retain for local UI integration. LAN/remote use needs authentication, transport protection, access control and a documented API security boundary. |
| Docker Compose | Retain for local deployment. NVIDIA runtime settings and site-level service operations are future extensions, not assumed configuration. |
| Model and dataset | Preserve current checkpoint and taxonomy. Training/data work is outside this architecture decision. |

## Future implementation phases

These phases are proposals and require their own scoped tasks and verification gates:

1. **Local baseline and operational measurements:** record camera-to-dashboard latency, inference rate, resource usage, stale/drop behavior and failure states on supported hardware. Keep the current model and semantics fixed.
2. **Hardware-aware inference:** define supported CPU/GPU providers, capability detection, initialization status, safe fallback and provider-specific compatibility tests. Validate CPU-only operation remains first-class.
3. **Local deployment hardening:** decide whether workstation-only loopback use remains the supported deployment boundary. Before LAN/edge use, implement and test authentication, TLS, access controls, persistence backup/retention and service recovery. The current WebSocket Origin allowlist is a browser-origin check, not authentication; HTTP APIs are unauthenticated.
4. **Multi-camera feasibility:** only after a concrete camera-source requirement, benchmark per-stream isolation, CPU/GPU scheduling, memory and SQLite write behavior. Decide between a single edge node and multiple independent nodes from evidence.
5. **Optional cloud management/reporting:** define data contract, node identity, consent/legal basis, minimization, encryption, retention, offline queue, idempotency and cost controls. Local monitoring must be tested while cloud is absent.
6. **Optional remote inference evaluation:** only if measured local constraints justify it. Compare end-to-end latency, network availability, privacy exposure, egress and inference cost against local CPU/GPU; define a local fallback and explicit operator status before any release.

## Risks and decisions requiring validation

1. **Camera source model:** the current browser-owned camera path requires an open browser and permission. Decide whether that is sufficient for workstation use or whether a headless edge/IP-camera source is a real requirement.
2. **GPU target:** no NVIDIA GPU exists on the target laptop. Validate an NVIDIA execution provider, host drivers, Docker GPU passthrough and fallback on separate supported hardware before promising it.
3. **Hardware policy:** choose explicit CPU/GPU selection versus automatic selection only after provider support exists. Define which failures permit fallback and how operators are told.
4. **Performance envelope:** measure each target device, resolution and camera count. Current configured FPS is not a multi-camera guarantee.
5. **Network exposure:** the current deployment is documented for loopback. WebSocket Origin checks do not authenticate clients, and HTTP APIs have no user authentication. LAN deployment is blocked on a broader security design and verification.
6. **Incident durability and retention:** SQLite is local and persistent in Compose, but backup, retention, disk-full handling and recovery procedures need operational validation.
7. **Cloud privacy and economics:** permitted metadata, footage policy, jurisdictions, storage/retention, egress, remote inference volume and operating budget are unresolved. No data should be sent to cloud until these are decided and implemented explicitly.
8. **Cloud outage semantics:** the local path is designed to operate without cloud because no cloud dependency exists. Any later sync service still needs durable offline/replay semantics and conflict rules.
9. **Safety policy authority:** cloud-distributed PPE rules must not silently override local active policy or convert incomplete configuration into a compliant state.
10. **Product scope:** keep this a local safety decision-support system; do not infer worker identity or present model output as certified safety assurance.

## Current implementation conflicts with the long-term target

These are boundaries to account for, not defects to fix in this documentation task:

- The present camera capture is browser-based, not a headless edge camera service.
- The existing backend explicitly initializes the detector for CPU; there is no NVIDIA provider selection or hardware discovery.
- The active capture lease and tracker/safety state are scoped to the current single camera session. Multi-camera isolation and scheduling are not implemented.
- SQLite and the in-process event hub are local single-node components. They do not replicate or coordinate across nodes.
- The current WebSocket/API boundary is intended for loopback. It does not provide the authentication and transport security required for untrusted LAN or internet exposure.
- There is no cloud sync, cloud configuration authority, remote reporting, or remote inference. This is consistent with the local-first decision, not a missing runtime dependency.

