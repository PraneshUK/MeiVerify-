"""SQLite scan ledger for persistent Scanned Documents History & Analytics."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from backend.config import DATA_DIR, DB_PATH


class ScanStore:
    def __init__(self, db_path: Path = DB_PATH) -> None:
        self.db_path = db_path
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=10.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS scans (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    module TEXT NOT NULL,
                    filename TEXT NOT NULL,
                    verdict TEXT NOT NULL,
                    risk_score REAL NOT NULL,
                    forensic_gate TEXT,
                    summary TEXT,
                    details_json TEXT NOT NULL,
                    thumbnail_url TEXT
                )
                """
            )
            conn.commit()

    def record_scan(
        self,
        module: str,
        filename: str,
        verdict: str,
        risk_score: float,
        forensic_gate: Optional[str] = None,
        summary: str = "",
        details: Optional[Dict[str, Any]] = None,
        thumbnail_url: Optional[str] = None,
    ) -> int:
        ts = datetime.now(timezone.utc).isoformat()
        clean_name = "".join(ch for ch in str(filename) if ord(ch) >= 32)[:255] or "unnamed"
        clean_summary = "".join(ch for ch in str(summary) if ord(ch) >= 32)[:500]
        clean_gate = "".join(ch for ch in str(forensic_gate) if ord(ch) >= 32)[:64] if forensic_gate else None
        payload = json.dumps(details or {}, default=str)
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO scans (created_at, module, filename, verdict, risk_score, forensic_gate, summary, details_json, thumbnail_url)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (ts, str(module)[:40], clean_name, str(verdict)[:64], float(risk_score), clean_gate, clean_summary, payload, thumbnail_url),
            )
            conn.commit()
            return int(cur.lastrowid)

    def list_scans(self, limit: int = 50, module: Optional[str] = None) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            if module:
                rows = conn.execute(
                    "SELECT * FROM scans WHERE module = ? ORDER BY id DESC LIMIT ?",
                    (module, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM scans ORDER BY id DESC LIMIT ?",
                    (limit,),
                ).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            try:
                d["details"] = json.loads(d.pop("details_json"))
            except Exception:
                d["details"] = {}
            out.append(d)
        return out

    def get_analytics(self) -> Dict[str, Any]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT id, created_at, module, verdict, risk_score, forensic_gate FROM scans ORDER BY id ASC"
            ).fetchall()
        total = len(rows)
        flagged = sum(
            1
            for r in rows
            if str(r["verdict"]).lower() in {"forged", "suspicious", "ai", "tampered", "ai generated"}
            or float(r["risk_score"]) >= 50.0
        )
        by_module: Dict[str, int] = {}
        timeline: List[Dict[str, Any]] = []
        for r in rows:
            m = str(r["module"])
            by_module[m] = by_module.get(m, 0) + 1
            timeline.append(
                {
                    "id": r["id"],
                    "created_at": r["created_at"],
                    "module": m,
                    "risk_score": round(float(r["risk_score"]), 2),
                    "verdict": r["verdict"],
                }
            )
        avg_risk = round(sum(float(r["risk_score"]) for r in rows) / total, 2) if total else 0.0
        return {
            "total_scanned": total,
            "flagged_count": flagged,
            "authentic_count": total - flagged,
            "avg_risk_score": avg_risk,
            "by_module": by_module,
            "timeline": timeline[-30:],
        }

    def clear(self) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM scans")
            conn.commit()
