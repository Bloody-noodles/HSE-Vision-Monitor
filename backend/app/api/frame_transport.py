"""Decoder and validation for M7's bounded WebSocket JPEG packet."""

import json
from datetime import datetime
from dataclasses import dataclass


MAX_HEADER_BYTES = 2048
MAX_JPEG_BYTES = 1024 * 1024
MAX_PACKET_BYTES = 4 + MAX_HEADER_BYTES + MAX_JPEG_BYTES
MAX_WIDTH = 1280
MAX_HEIGHT = 720


class InvalidFramePacket(ValueError):
    pass


@dataclass(frozen=True, slots=True)
class FramePacket:
    session_id: str
    sequence: int
    captured_at: str
    width: int
    height: int
    jpeg: bytes


def jpeg_dimensions(jpeg: bytes) -> tuple[int, int]:
    """Read JPEG SOF dimensions before OpenCV allocates a decoded frame."""
    if not jpeg.startswith(b"\xff\xd8"):
        raise InvalidFramePacket("invalid JPEG start marker")
    offset = 2
    while offset + 4 <= len(jpeg):
        if jpeg[offset] != 0xFF:
            raise InvalidFramePacket("invalid JPEG marker sequence")
        while offset < len(jpeg) and jpeg[offset] == 0xFF:
            offset += 1
        if offset >= len(jpeg):
            break
        marker = jpeg[offset]
        offset += 1
        if marker in (0xD8, 0xD9, 0x01) or 0xD0 <= marker <= 0xD7:
            if marker == 0xD9:
                break
            continue
        if offset + 2 > len(jpeg):
            break
        segment_length = int.from_bytes(jpeg[offset:offset + 2], "big")
        if segment_length < 2 or offset + segment_length > len(jpeg):
            raise InvalidFramePacket("invalid JPEG segment length")
        if marker in {0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF}:
            if segment_length < 7:
                raise InvalidFramePacket("invalid JPEG size header")
            height = int.from_bytes(jpeg[offset + 3:offset + 5], "big")
            width = int.from_bytes(jpeg[offset + 5:offset + 7], "big")
            return width, height
        offset += segment_length
    raise InvalidFramePacket("JPEG dimensions could not be determined")


def parse_frame_packet(packet: bytes) -> FramePacket:
    if not isinstance(packet, bytes) or len(packet) < 5 or len(packet) > MAX_PACKET_BYTES:
        raise InvalidFramePacket("frame packet size is invalid")
    header_size = int.from_bytes(packet[:4], "big")
    if header_size < 2 or header_size > MAX_HEADER_BYTES or 4 + header_size >= len(packet):
        raise InvalidFramePacket("frame header size is invalid")
    try:
        header = json.loads(packet[4:4 + header_size].decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise InvalidFramePacket("frame header is invalid JSON") from exc
    if not isinstance(header, dict):
        raise InvalidFramePacket("frame header must be an object")
    jpeg = packet[4 + header_size:]
    if len(jpeg) > MAX_JPEG_BYTES or not jpeg.startswith(b"\xff\xd8") or not jpeg.endswith(b"\xff\xd9"):
        raise InvalidFramePacket("frame must contain one bounded JPEG image")
    actual_width, actual_height = jpeg_dimensions(jpeg)
    session_id, sequence = header.get("session_id"), header.get("sequence")
    width, height, captured_at = header.get("width"), header.get("height"), header.get("captured_at")
    if not isinstance(session_id, str) or not session_id or len(session_id) > 64:
        raise InvalidFramePacket("session_id is invalid")
    if isinstance(sequence, bool) or not isinstance(sequence, int) or sequence < 1:
        raise InvalidFramePacket("sequence must be a positive integer")
    if any(isinstance(v, bool) or not isinstance(v, int) for v in (width, height)):
        raise InvalidFramePacket("frame dimensions must be integers")
    if not 1 <= width <= MAX_WIDTH or not 1 <= height <= MAX_HEIGHT:
        raise InvalidFramePacket("frame dimensions exceed the allowed bounds")
    if (width, height) != (actual_width, actual_height):
        raise InvalidFramePacket("JPEG dimensions do not match the frame header")
    if not isinstance(captured_at, str) or len(captured_at) > 40:
        raise InvalidFramePacket("captured_at must be an ISO timestamp string")
    try:
        parsed_time = datetime.fromisoformat(captured_at.replace("Z", "+00:00"))
    except ValueError as exc:
        raise InvalidFramePacket("captured_at must be an ISO timestamp string") from exc
    if parsed_time.tzinfo is None:
        raise InvalidFramePacket("captured_at must include a timezone")
    return FramePacket(session_id, sequence, captured_at, width, height, jpeg)


def decode_jpeg(packet: FramePacket):
    try:
        import cv2
        import numpy as np
    except ImportError as exc:
        raise RuntimeError("OpenCV and NumPy are required for browser frame decoding") from exc
    frame = cv2.imdecode(np.frombuffer(packet.jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
    if frame is None or frame.shape[:2] != (packet.height, packet.width):
        raise InvalidFramePacket("decoded JPEG dimensions do not match the frame header")
    return frame

