"""SQLite persistence using the Python standard library."""

from datetime import datetime, timezone
from contextlib import contextmanager
import json
from pathlib import Path
import sqlite3
from typing import Any, Mapping
from uuid import uuid4


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class IncidentNotFound(LookupError):
    pass


class InvalidIncidentTransition(ValueError):
    pass


class SQLiteRepository:
    def __init__(self, database_path: str | Path) -> None:
        self.database_path = Path(database_path)

    def _connect(self) -> sqlite3.Connection:
        if str(self.database_path) != ":memory:":
            self.database_path.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(str(self.database_path), timeout=5.0)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("PRAGMA busy_timeout = 5000")
        return connection

    @contextmanager
    def _connection(self):
        connection = self._connect()
        try:
            with connection:
                yield connection
        finally:
            connection.close()

    def initialize(self) -> None:
        with self._connection() as connection:
            connection.execute("PRAGMA journal_mode = WAL")
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS incidents (
                    incident_id TEXT PRIMARY KEY,
                    camera_id TEXT NOT NULL,
                    track_id INTEGER,
                    event_type TEXT NOT NULL,
                    severity TEXT NOT NULL CHECK (severity IN ('amber', 'red', 'critical')),
                    confidence REAL CHECK (confidence IS NULL OR (confidence >= 0 AND confidence <= 1)),
                    occurred_at TEXT NOT NULL,
                    last_seen_at TEXT NOT NULL,
                    status TEXT NOT NULL CHECK (status IN ('pending_review', 'acknowledged', 'resolved', 'false_alarm')),
                    evidence_ref TEXT,
                    operator_note TEXT,
                    occurrence_count INTEGER NOT NULL DEFAULT 1 CHECK (occurrence_count >= 1),
                    dedupe_key TEXT NOT NULL,
                    metadata_json TEXT NOT NULL,
                    acknowledged_at TEXT,
                    resolved_at TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS incidents_occurred_idx ON incidents(occurred_at DESC);
                CREATE INDEX IF NOT EXISTS incidents_status_idx ON incidents(status);
                CREATE INDEX IF NOT EXISTS incidents_type_idx ON incidents(event_type);
                CREATE UNIQUE INDEX IF NOT EXISTS incidents_active_dedupe_idx
                    ON incidents(dedupe_key) WHERE status IN ('pending_review', 'acknowledged');
                CREATE TABLE IF NOT EXISTS incident_events (
                    event_id TEXT PRIMARY KEY,
                    incident_id TEXT NOT NULL REFERENCES incidents(incident_id),
                    action TEXT NOT NULL,
                    occurred_at TEXT NOT NULL,
                    metadata_json TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS zones (
                    zone_id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    polygon_json TEXT NOT NULL,
                    enabled INTEGER NOT NULL,
                    severity TEXT NOT NULL,
                    description TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS settings (
                    setting_key TEXT PRIMARY KEY,
                    setting_value TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                """
            )

    def check(self) -> bool:
        with self._connection() as connection:
            return connection.execute("SELECT 1").fetchone()[0] == 1

    def get_setting(self, key: str) -> Any | None:
        with self._connection() as connection:
            row = connection.execute("SELECT setting_value FROM settings WHERE setting_key = ?", (key,)).fetchone()
            return json.loads(row[0]) if row else None

    def set_setting(self, key: str, value: Any) -> None:
        now = utc_now()
        with self._connection() as connection:
            connection.execute(
                "INSERT INTO settings(setting_key, setting_value, updated_at) VALUES (?, ?, ?) "
                "ON CONFLICT(setting_key) DO UPDATE SET setting_value=excluded.setting_value, updated_at=excluded.updated_at",
                (key, json.dumps(value, separators=(",", ":")), now),
            )

    def save_zone(self, zone: Mapping[str, Any]) -> dict:
        now = utc_now()
        polygon = zone["polygon"]
        with self._connection() as connection:
            connection.execute(
                "INSERT INTO zones(zone_id, name, polygon_json, enabled, severity, description, updated_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?) ON CONFLICT(zone_id) DO UPDATE SET "
                "name=excluded.name, polygon_json=excluded.polygon_json, enabled=excluded.enabled, "
                "severity=excluded.severity, description=excluded.description, updated_at=excluded.updated_at",
                (zone["zone_id"], zone["name"], json.dumps(polygon), int(zone["enabled"]), zone["severity"], zone["description"], now),
            )
        return self.get_zone(zone["zone_id"])

    def list_zones(self) -> list[dict]:
        with self._connection() as connection:
            rows = connection.execute("SELECT * FROM zones ORDER BY zone_id").fetchall()
        return [self._zone_dict(row) for row in rows]

    def delete_zone(self, zone_id: str) -> bool:
        with self._connection() as connection:
            cursor = connection.execute("DELETE FROM zones WHERE zone_id = ?", (zone_id,))
            return cursor.rowcount > 0

    def get_zone(self, zone_id: str) -> dict:
        with self._connection() as connection:
            row = connection.execute("SELECT * FROM zones WHERE zone_id = ?", (zone_id,)).fetchone()
        if row is None:
            raise KeyError(zone_id)
        return self._zone_dict(row)

    @staticmethod
    def _zone_dict(row: sqlite3.Row) -> dict:
        return {
            "zone_id": row["zone_id"], "name": row["name"], "polygon": json.loads(row["polygon_json"]),
            "enabled": bool(row["enabled"]), "severity": row["severity"], "description": row["description"],
            "updated_at": row["updated_at"],
        }

    def record_safety_event(self, event: Mapping[str, Any], camera_id: str) -> dict | None:
        event_type = str(event["violation_type"])
        track_id = event.get("track_id")
        event_id = str(event["event_id"])
        occurred_at = str(event["timestamp"])
        dedupe_key = f"{camera_id}:{track_id}:{event_type}"
        now = utc_now()
        cleared_incident_id = None
        with self._connection() as connection:
            existing_event = connection.execute("SELECT incident_id FROM incident_events WHERE event_id = ?", (event_id,)).fetchone()
            if existing_event:
                return self.get_incident(existing_event[0])

            if event.get("action") == "cleared":
                incident = connection.execute(
                    "SELECT incident_id FROM incidents WHERE dedupe_key = ? AND status IN ('pending_review', 'acknowledged')",
                    (dedupe_key,),
                ).fetchone()
                if incident is None:
                    return None
                incident_id = incident[0]
                connection.execute(
                    "UPDATE incidents SET status='resolved', resolved_at=?, last_seen_at=?, updated_at=? WHERE incident_id=?",
                    (occurred_at, occurred_at, now, incident_id),
                )
                connection.execute(
                    "INSERT INTO incident_events VALUES (?, ?, 'cleared', ?, ?)",
                    (event_id, incident_id, occurred_at, json.dumps(dict(event), separators=(",", ":"))),
                )
                cleared_incident_id = incident_id
            else:
                incident = connection.execute(
                    "SELECT incident_id FROM incidents WHERE dedupe_key = ? AND status IN ('pending_review', 'acknowledged')",
                    (dedupe_key,),
                ).fetchone()
                if incident:
                    incident_id = incident[0]
                    connection.execute(
                        "UPDATE incidents SET occurrence_count=occurrence_count+1, last_seen_at=?, updated_at=?, "
                        "metadata_json=? WHERE incident_id=?",
                        (occurred_at, now, json.dumps(dict(event), separators=(",", ":")), incident_id),
                    )
                else:
                    incident_id = str(uuid4())
                    metadata = dict(event)
                    connection.execute(
                        "INSERT INTO incidents(incident_id, camera_id, track_id, event_type, severity, confidence, occurred_at, "
                        "last_seen_at, status, evidence_ref, operator_note, occurrence_count, dedupe_key, metadata_json, created_at, updated_at) "
                        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'pending_review', NULL, NULL, 1, ?, ?, ?, ?)",
                        (incident_id, camera_id, track_id, event_type, event.get("severity", "red"), event.get("confidence"),
                         occurred_at, occurred_at, dedupe_key, json.dumps(metadata, separators=(",", ":")), now, now),
                    )
                connection.execute(
                    "INSERT INTO incident_events VALUES (?, ?, 'raised', ?, ?)",
                    (event_id, incident_id, occurred_at, json.dumps(dict(event), separators=(",", ":"))),
                )
        return self.get_incident(cleared_incident_id or incident_id)

    def get_incident(self, incident_id: str) -> dict:
        with self._connection() as connection:
            row = connection.execute("SELECT * FROM incidents WHERE incident_id = ?", (incident_id,)).fetchone()
            event_rows = connection.execute("SELECT event_id, action, occurred_at, metadata_json FROM incident_events WHERE incident_id = ? ORDER BY occurred_at", (incident_id,)).fetchall()
        if row is None:
            raise IncidentNotFound(incident_id)
        return self._incident_dict(row, event_rows)

    def list_incidents(
        self, *, status: str | None = None, event_type: str | None = None, severity: str | None = None,
        track_id: int | None = None, limit: int = 50, offset: int = 0,
    ) -> dict:
        clauses, values = [], []
        if status == "outstanding":
            clauses.append("status IN (?, ?)")
            values.extend(("pending_review", "acknowledged"))
        elif status is not None:
            clauses.append("status = ?")
            values.append(status)
        for column, value in (("event_type", event_type), ("severity", severity), ("track_id", track_id)):
            if value is not None:
                clauses.append(f"{column} = ?")
                values.append(value)
        where = " WHERE " + " AND ".join(clauses) if clauses else ""
        with self._connection() as connection:
            total = connection.execute(f"SELECT COUNT(*) FROM incidents{where}", values).fetchone()[0]
            rows = connection.execute(
                f"SELECT * FROM incidents{where} ORDER BY occurred_at DESC LIMIT ? OFFSET ?", (*values, limit, offset)
            ).fetchall()
            incidents = [
                self._incident_dict(row, connection.execute(
                    "SELECT event_id, action, occurred_at, metadata_json FROM incident_events WHERE incident_id = ? ORDER BY occurred_at",
                    (row["incident_id"],),
                ).fetchall()) for row in rows
            ]
        return {"items": incidents, "total": total, "limit": limit, "offset": offset}

    def delete_resolved_incidents(self) -> int:
        """Permanently delete resolved incidents and their event history only."""
        with self._connection() as connection:
            connection.execute("BEGIN IMMEDIATE")
            connection.execute(
                "DELETE FROM incident_events WHERE incident_id IN "
                "(SELECT incident_id FROM incidents WHERE status = 'resolved')"
            )
            cursor = connection.execute(
                "DELETE FROM incidents WHERE status = 'resolved'"
            )
            return cursor.rowcount

    @staticmethod
    def _incident_dict(row: sqlite3.Row, event_rows: list[sqlite3.Row]) -> dict:
        return {
            "incident_id": row["incident_id"], "camera_id": row["camera_id"], "track_id": row["track_id"],
            "event_type": row["event_type"], "severity": row["severity"], "confidence": row["confidence"],
            "occurred_at": row["occurred_at"], "last_seen_at": row["last_seen_at"], "status": row["status"],
            "evidence_ref": row["evidence_ref"], "operator_note": row["operator_note"],
            "occurrence_count": row["occurrence_count"], "metadata": json.loads(row["metadata_json"]),
            "acknowledged_at": row["acknowledged_at"], "resolved_at": row["resolved_at"],
            "created_at": row["created_at"], "updated_at": row["updated_at"],
            "events": [{"event_id": event["event_id"], "action": event["action"], "occurred_at": event["occurred_at"], "metadata": json.loads(event["metadata_json"])} for event in event_rows],
        }

    def acknowledge(self, incident_id: str, note: str | None = None) -> dict:
        return self._transition(incident_id, "acknowledged", note)

    def resolve(self, incident_id: str, note: str | None = None) -> dict:
        return self._transition(incident_id, "resolved", note)

    def _transition(self, incident_id: str, status: str, note: str | None) -> dict:
        now = utc_now()
        with self._connection() as connection:
            row = connection.execute("SELECT status, operator_note FROM incidents WHERE incident_id = ?", (incident_id,)).fetchone()
            if row is None:
                raise IncidentNotFound(incident_id)
            current = row["status"]
            if status == "acknowledged" and current == "pending_review":
                connection.execute(
                    "UPDATE incidents SET status=?, acknowledged_at=?, operator_note=?, updated_at=? WHERE incident_id=?",
                    (status, now, note, now, incident_id),
                )
            elif status == "acknowledged" and current == "acknowledged":
                if note is not None:
                    connection.execute("UPDATE incidents SET operator_note=?, updated_at=? WHERE incident_id=?", (note, now, incident_id))
            elif status == "resolved" and current in {"pending_review", "acknowledged"}:
                connection.execute(
                    "UPDATE incidents SET status=?, resolved_at=?, operator_note=COALESCE(?, operator_note), updated_at=? WHERE incident_id=?",
                    (status, now, note, now, incident_id),
                )
            elif current != status:
                raise InvalidIncidentTransition(f"cannot move incident from {current} to {status}")
        return self.get_incident(incident_id)

    def statistics(self) -> dict:
        with self._connection() as connection:
            total = connection.execute("SELECT COUNT(*) FROM incidents").fetchone()[0]
            statuses = {row[0]: row[1] for row in connection.execute("SELECT status, COUNT(*) FROM incidents GROUP BY status")}
            event_types = {row[0]: row[1] for row in connection.execute("SELECT event_type, COUNT(*) FROM incidents GROUP BY event_type")}
        return {"total_incidents": total, "by_status": statuses, "by_event_type": event_types}
