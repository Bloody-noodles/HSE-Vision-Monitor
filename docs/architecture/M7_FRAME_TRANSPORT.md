# M7 Browser Frame Transport

## Protocol v1

The browser sends camera frames to the existing `/ws/monitor` WebSocket. It first sends a text envelope `{ "type": "attach_camera", "version": 1, "payload": { "session_id": "..." } }`. The backend accepts one capture client for the current active HTTP-created camera session. After attachment, each binary WebSocket message contains a 4-byte unsigned big-endian header length, a UTF-8 JSON header, then one complete JPEG byte stream. Header fields are `session_id`, `sequence` (positive, strictly increasing integer for the session), `captured_at` (ISO 8601 UTC string), `width`, and `height`.

Limits: source dimensions are each at most 1280x720 and at least 1; JPEG data is at most 1 MiB; the JSON header is at most 2048 bytes; total packet size is at most 1 MiB + 2052 bytes. Only JPEG SOI/EOI framed packets are decoded. Decoded dimensions must equal the header and remain within limits. The backend validates the packet before invoking M4 `MonitoringService.process_frame()`. The browser canvas preserves aspect ratio and downsizes before encoding at JPEG quality 0.75.

Sequence values persist for the active session across WebSocket reconnects. A stale or duplicate sequence is rejected. Starting a new camera session resets the sequence. Frames submitted while the session is stopped, is attached elsewhere, or inference is unavailable are rejected; the UI keeps camera capture and inference readiness as separate statuses.

The client allows only one frame in flight, sends at approximately 3 FPS, and drops newly captured frames while awaiting the per-sequence `frame_result` response. It does not build an unbounded queue. Backend frame inference runs through the existing serialized M4/M5 service and is off the event loop. No JPEG is written to disk. On socket loss, browser capture remains active during bounded reconnect retries; a successful reattach is followed by HTTP refresh of status and incidents. Stop cancels capture/timers, closes the socket, stops every media track, and invalidates the backend session.

Server replies to each accepted packet with `frame_result` containing session ID, sequence, processing status, and timestamp; invalid packets receive an `error` envelope and are not inferred. Existing broadcast event envelopes (`detections`, `compliance`, `safety_event`, `incident`, and `status`) remain unchanged. A connection can attach only once; disconnect releases its capture lease but leaves the session and sequence available for reconnect.

This protocol uses the existing OpenCV decoder and does not add a dependency.

## WebSocket Origin policy

The `/ws/monitor` endpoint accepts browser connections only when the `Origin` header exactly matches `http://127.0.0.1:5173` or `http://localhost:5173`, the local frontend origins used by the current Compose and development setup. Other origins and connections with no `Origin` header are closed with WebSocket policy-violation code 1008 before subscription or frame handling. Missing origins are rejected deliberately because the supported client is a browser, which supplies this header; command-line or other non-browser clients must send one of the allowed values. This is a browser-origin check, not authentication, and the backend should remain bound to loopback for local use.
