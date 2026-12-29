# Industrial HSE Vision Monitor

An engineering prototype exploring browser-based computer vision as decision support for reviewing visible people, personal protective equipment (PPE), and safety events.

## The problem

Workplace safety personnel may need to observe camera views, compare visible PPE with configured requirements, and keep track of events that need review. This project explores how a local browser and backend can support that workflow while preserving an indeterminate outcome when image evidence is insufficient.

## Implemented capabilities

- Browser camera capture and live monitoring dashboard.
- Detection of people and six PPE classes: Boots, Gloves, Goggles, Helmet, Mask, and Safety Vest.
- Person tracking and PPE-to-person association.
- Configurable PPE requirements and restricted-zone rules.
- Compliant, non-compliant, and indeterminate assessments.
- Incident generation, persistence, acknowledgement, and resolution.
- Overview, Live Monitoring, Incidents, and Configuration sections.
- Local inference and persistence; cloud services are not required for the current monitoring path.

## Technology

React, TypeScript, and Vite provide the browser interface. A Python FastAPI backend validates browser-sent JPEG frames, runs CPU-based YOLO object detection and person tracking, applies separate safety rules, and stores local configuration and incident lifecycle records in SQLite. WebSocket carries frames to the backend and returns monitoring events to the dashboard.

## Architecture

![Industrial HSE Vision Monitor system architecture](PORTFOLIO_ARCHITECTURE.svg)

See the [portfolio presentation](PORTFOLIO_PRESENTATION.md) for architecture details, engineering decisions, testing evidence limits, and product limitations.

## Prototype and publication status

This is an engineering prototype and decision-support tool, not a certified industrial safety system. Detection and assessment can be wrong or uncertain, and no fixed real-time rate is guaranteed. The complete application is not cleared for public redistribution: third-party dependency licensing and model, dataset, and other asset rights remain under review. The project owner's intended MIT scope is original project code only; this portfolio package makes no legal-clearance claim.
