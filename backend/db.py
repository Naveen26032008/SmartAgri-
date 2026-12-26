"""SQLite persistence layer for SmartAgri AI scan history and analytics."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

DB_PATH = Path(__file__).resolve().parent.parent / "data" / "smartagri.db"


def get_connection() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    with get_connection() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS scans (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                filename TEXT NOT NULL,
                label_key TEXT NOT NULL,
                crop_name TEXT NOT NULL,
                disease_name TEXT NOT NULL,
                pathogen_type TEXT NOT NULL,
                severity TEXT NOT NULL,
                confidence REAL NOT NULL,
                is_healthy INTEGER NOT NULL,
                location_name TEXT,
                temperature_c REAL,
                humidity_pct REAL,
                top_predictions_json TEXT NOT NULL,
                thumbnail_b64 TEXT,
                notes TEXT
            )
            """
        )
        conn.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_scans_created_at
            ON scans(created_at DESC)
            """
        )
        conn.commit()


def save_scan(
    *,
    filename: str,
    label_key: str,
    crop_name: str,
    disease_name: str,
    pathogen_type: str,
    severity: str,
    confidence: float,
    is_healthy: bool,
    top_predictions: list[dict[str, Any]],
    thumbnail_b64: str | None = None,
    location_name: str | None = None,
    temperature_c: float | None = None,
    humidity_pct: float | None = None,
    notes: str | None = None,
) -> dict[str, Any]:
    created_at = datetime.now(timezone.utc).isoformat()
    with get_connection() as conn:
        cur = conn.execute(
            """
            INSERT INTO scans (
                created_at, filename, label_key, crop_name, disease_name,
                pathogen_type, severity, confidence, is_healthy,
                location_name, temperature_c, humidity_pct,
                top_predictions_json, thumbnail_b64, notes
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                created_at,
                filename,
                label_key,
                crop_name,
                disease_name,
                pathogen_type,
                severity,
                float(confidence),
                1 if is_healthy else 0,
                location_name,
                temperature_c,
                humidity_pct,
                json.dumps(top_predictions),
                thumbnail_b64,
                notes,
            ),
        )
        conn.commit()
        scan_id = int(cur.lastrowid)
    return {
        "id": scan_id,
        "created_at": created_at,
        "filename": filename,
        "label_key": label_key,
        "crop_name": crop_name,
        "disease_name": disease_name,
        "pathogen_type": pathogen_type,
        "severity": severity,
        "confidence": float(confidence),
        "is_healthy": is_healthy,
        "location_name": location_name,
        "temperature_c": temperature_c,
        "humidity_pct": humidity_pct,
        "top_predictions": top_predictions,
        "thumbnail_b64": thumbnail_b64,
        "notes": notes,
    }


def _row_to_dict(row: sqlite3.Row) -> dict[str, Any]:
    return {
        "id": row["id"],
        "created_at": row["created_at"],
        "filename": row["filename"],
        "label_key": row["label_key"],
        "crop_name": row["crop_name"],
        "disease_name": row["disease_name"],
        "pathogen_type": row["pathogen_type"],
        "severity": row["severity"],
        "confidence": row["confidence"],
        "is_healthy": bool(row["is_healthy"]),
        "location_name": row["location_name"],
        "temperature_c": row["temperature_c"],
        "humidity_pct": row["humidity_pct"],
        "top_predictions": json.loads(row["top_predictions_json"]),
        "thumbnail_b64": row["thumbnail_b64"],
        "notes": row["notes"],
    }


def list_scans(
    *,
    limit: int = 100,
    pathogen_type: str | None = None,
    search: str | None = None,
) -> list[dict[str, Any]]:
    clauses: list[str] = []
    params: list[Any] = []
    if pathogen_type and pathogen_type.lower() != "all":
        clauses.append("LOWER(pathogen_type) = LOWER(?)")
        params.append(pathogen_type)
    if search:
        pattern = f"%{search.strip()}%"
        clauses.append(
            "(crop_name LIKE ? OR disease_name LIKE ? OR filename LIKE ? OR COALESCE(location_name, '') LIKE ?)"
        )
        params.extend([pattern, pattern, pattern, pattern])

    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    sql = f"SELECT * FROM scans {where_sql} ORDER BY created_at DESC LIMIT ?"
    params.append(max(1, min(limit, 500)))

    with get_connection() as conn:
        rows = conn.execute(sql, params).fetchall()
    return [_row_to_dict(r) for r in rows]


def get_scan(scan_id: int) -> dict[str, Any] | None:
    with get_connection() as conn:
        row = conn.execute("SELECT * FROM scans WHERE id = ?", (scan_id,)).fetchone()
    return _row_to_dict(row) if row else None


def delete_scan(scan_id: int) -> bool:
    with get_connection() as conn:
        cur = conn.execute("DELETE FROM scans WHERE id = ?", (scan_id,))
        conn.commit()
        return cur.rowcount > 0


def get_analytics() -> dict[str, Any]:
    with get_connection() as conn:
        total = conn.execute("SELECT COUNT(*) FROM scans").fetchone()[0]
        avg_conf = conn.execute("SELECT AVG(confidence) FROM scans").fetchone()[0] or 0.0
        healthy_count = conn.execute(
            "SELECT COUNT(*) FROM scans WHERE is_healthy = 1"
        ).fetchone()[0]
        by_type_rows = conn.execute(
            "SELECT pathogen_type, COUNT(*) AS cnt FROM scans GROUP BY pathogen_type ORDER BY cnt DESC"
        ).fetchall()
        by_crop_rows = conn.execute(
            "SELECT crop_name, COUNT(*) AS cnt FROM scans GROUP BY crop_name ORDER BY cnt DESC LIMIT 8"
        ).fetchall()
        recent_critical = conn.execute(
            "SELECT COUNT(*) FROM scans WHERE severity IN ('High', 'Critical')"
        ).fetchone()[0]

    by_type = {r["pathogen_type"]: r["cnt"] for r in by_type_rows}
    by_crop = [{"crop": r["crop_name"], "count": r["cnt"]} for r in by_crop_rows]
    return {
        "total_scans": total,
        "healthy_scans": healthy_count,
        "diseased_scans": total - healthy_count,
        "high_risk_scans": recent_critical,
        "avg_confidence": round(float(avg_conf), 4),
        "by_pathogen_type": by_type,
        "top_crops": by_crop,
    }
