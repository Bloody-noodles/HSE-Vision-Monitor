# Industrial HSE Vision Monitor

## Project overview

Industrial HSE Vision Monitor is an engineering prototype that explores how browser-based computer vision can help workplace safety personnel review whether selected people and personal protective equipment (PPE) are visible in a monitored scene.

The problem it addresses is the effort involved in observing a camera view, checking visible PPE against configured requirements, and keeping track of safety events that need review. The intended users are safety personnel or operators working at a local workstation. The software provides decision-support information; it does not replace site procedures or a qualified safety professional.

This is a prototype, not a certified industrial safety system. It has not been presented here as independently validated for industrial deployment.

## Core capabilities

The current application includes:

- Browser camera capture and a live monitoring view.
- Detection of people and these PPE classes: Boots, Gloves, Goggles, Helmet, Mask, and Safety Vest.
- Association of detected PPE with tracked people.
- Configurable PPE requirements and restricted-zone rules.
- Compliance assessments, including an indeterminate state when the available image evidence is insufficient.
- Safety-event and incident generation, with incidents persisted for later review.
- Incident acknowledgement and resolution.
- A dashboard with Overview, Live Monitoring, Incidents, and Configuration sections.
- Local-first processing and persistence. Cloud services are not required for the current monitoring path.

These capabilities describe implemented project behavior, not a claim that every detection or assessment is correct.

## System architecture

The browser frontend is built with React, TypeScript, and Vite. It requests camera access, captures frames in the browser, and sends bounded JPEG packets to a local FastAPI backend over WebSocket. The backend validates and decodes the packets, invokes the YOLO-based detector, tracks people, associates PPE detections, evaluates configured safety rules, and publishes results back to the dashboard. SQLite stores local configuration and incident lifecycle records.

At a high level, the data path is: browser camera → React dashboard and frame encoding → local WebSocket transport → FastAPI validation and monitoring service → YOLO-based detection and person tracking → PPE association and safety assessment → local SQLite settings and incident records → dashboard detections, status, and incident updates.

The detector reports objects and their locations. The safety engine interprets those detections against configured requirements and zone rules. This boundary keeps model output separate from policy decisions. The current inference path is CPU-only.

Camera frames are captured by the browser rather than by the backend container. The architecture documents bounded frame submission and sequence correlation. The frame ingress is documented not to write incoming JPEG frames to disk. This is a local-first design choice, not a privacy certification or a statement that all application data has no retention.

## Engineering decisions

### Keep perception separate from safety rules

Object detection answers what the model sees and where it appears. PPE association and the safety engine apply the configured policy. Keeping those responsibilities separate makes it easier to review model output, configuration, and rule outcomes without presenting a model label as a complete safety decision.

### Preserve unknown and indeterminate outcomes

A camera image may not provide enough evidence to decide whether PPE is present or absent. Occlusion, cropping, lighting, camera angle, and small objects can make an assessment uncertain. The application can report an indeterminate result instead of converting uncertainty into either compliance or a violation. This reduces false certainty but does not remove detection error.

### Persist incidents for review

Safety events create incident records that can be reviewed after the frame that produced them. Persistence supports acknowledgement and resolution workflows and allows incident status to survive application refreshes. Incident records remain decision-support information and require human review.

### Keep the core path local

The browser sends frames to the local backend, where inference and safety assessment take place. The current monitoring workflow does not depend on a cloud service. This limits routine frame transport to the local application path, while local settings and incident records remain on the workstation or its configured local storage. Any future sharing of footage or incident data would need separate privacy, access, retention, and rights decisions.

### Be honest about hardware limits

Inference currently runs on CPU. Processing speed depends on hardware and scene conditions; no fixed real-time rate is guaranteed. GPU provider selection, multi-camera orchestration, remote inference, and cloud management are not implemented in the current application.

## Testing and demonstrated behavior

The project’s publication audit identifies automated test suites for backend API behavior, safety and visibility assessment, vision integration, dashboard behavior, detection overlays, frame protocol, and latest-frame correlation. The reviewed publication and licensing documents do not provide one current, consolidated passing test run, so this presentation makes no claim about aggregate test results or coverage.

The system architecture records a user-reported successful physical browser-camera, backend, and YOLO dashboard validation. That statement records a prior demonstration report; this document does not repeat or independently verify the test. No detection accuracy, PPE classification rate, throughput, latency, or industrial validation metric is claimed.

## Limitations and future development

Current limitations include:

- CPU-only inference can make analysed results arrive more slowly than the live camera preview.
- Detection and PPE association can be wrong or uncertain. Operators must review uncertain results.
- Model and dataset validation evidence is limited and does not establish performance across workplaces, cameras, populations, or operating conditions.
- Rights to redistribute the trained model and training dataset have not been established.
- Public release of the complete application is on hold pending third-party licensing and asset-rights review.
- The present camera workflow depends on a browser with camera permission. Headless camera acquisition and multi-camera orchestration are not implemented.
- GPU acceleration, hardware-aware provider selection, cloud management, and remote inference are not implemented.

Possible future work includes validating performance on additional representative data, improving hardware support, and evaluating multi-camera or cloud-assisted options. These are possible extensions, not current capabilities or commitments.

## Technology summary

Technologies used by the current application:

- React, TypeScript, and Vite for the browser dashboard.
- Python and FastAPI for the backend API and monitoring service.
- YOLO-based computer-vision integration for object detection.
- ByteTrack for person tracking.
- OpenCV for frame decoding and preprocessing.
- WebSocket for browser-to-backend frame transport and result events.
- SQLite for local configuration and incident persistence.

This summary excludes isolated benchmark packages and experimental tooling that are not production components.

## Project and publication status

Industrial HSE Vision Monitor is an engineering prototype. Public release of the complete application is currently on hold pending qualified review of third-party dependency licensing, including the deployed Ultralytics-related packages, as well as review of model, dataset, and other asset rights.

The project owner intends the existing remote MIT licence to cover original project code only. This statement is not a conclusion about the scope or legal effect of the combined application. No Ultralytics Enterprise agreement is claimed or implied. No permission to redistribute the model checkpoint, dataset, or workplace captures is claimed or implied.

This presentation is documentation only. It does not provide installation instructions, distribute runtime assets, or grant rights to any third-party component.

