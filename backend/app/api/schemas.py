"""Validated HTTP and WebSocket payload contracts for M6."""

import math
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from backend.app.safety.association import PPE_CLASS_NAMES
from backend.app.safety.zones import SafetyZone


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class CameraStartRequest(StrictModel):
    source: str = "browser"

    @field_validator("source")
    @classmethod
    def only_browser_source(cls, value: str) -> str:
        if value != "browser":
            raise ValueError("M6 supports the planned browser capture source only")
        return value


class CameraSession(StrictModel):
    session_id: str | None
    state: str
    source: str
    camera_connected: bool
    inference_configured: bool
    detail: str


class ZoneRequest(StrictModel):
    zone_id: str = Field(min_length=1, max_length=64, pattern=r"^[A-Za-z0-9_.-]+$")
    name: str = Field(min_length=1, max_length=120)
    polygon: list[tuple[float, float]] = Field(min_length=3, max_length=128)
    enabled: bool = True
    severity: str = "red"
    description: str = Field(default="", max_length=500)

    @field_validator("name")
    @classmethod
    def trim_zone_name(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("name must not be blank")
        return value

    @field_validator("polygon", mode="before")
    @classmethod
    def reject_boolean_or_nonfinite_coordinates(cls, value):
        if not isinstance(value, (list, tuple)):
            raise ValueError("polygon must be a list of coordinate pairs")
        for point in value:
            if not isinstance(point, (list, tuple)) or len(point) != 2:
                raise ValueError("polygon points must be coordinate pairs")
            if any(isinstance(coordinate, bool) or not isinstance(coordinate, (int, float)) or not math.isfinite(coordinate) for coordinate in point):
                raise ValueError("polygon coordinates must be finite numbers")
        return value

    @model_validator(mode="after")
    def valid_zone_geometry(self):
        try:
            SafetyZone(self.zone_id, self.name.strip(), tuple(self.polygon), self.enabled, self.severity, self.description)
        except (ValueError, TypeError) as exc:
            raise ValueError(str(exc)) from exc
        return self


class PPEConfigRequest(StrictModel):
    required_classes: list[str] = Field(max_length=len(PPE_CLASS_NAMES))

    @field_validator("required_classes")
    @classmethod
    def valid_unique_classes(cls, values: list[str]) -> list[str]:
        if len(values) != len(set(values)):
            raise ValueError("required_classes must not contain duplicates")
        invalid = set(values) - set(PPE_CLASS_NAMES)
        if invalid:
            raise ValueError(f"unsupported PPE classes: {sorted(invalid)}")
        return sorted(values)


class IncidentNoteRequest(StrictModel):
    note: str | None = Field(default=None, max_length=2000)

    @field_validator("note")
    @classmethod
    def strip_note(cls, value: str | None) -> str | None:
        if value is not None:
            value = value.strip()
        return value or None


class WebSocketEnvelope(StrictModel):
    type: str = Field(min_length=1, max_length=40)
    version: int = Field(ge=1, le=1)
    payload: dict = Field(default_factory=dict)
