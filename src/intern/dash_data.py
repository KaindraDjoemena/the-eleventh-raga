"""Read-only queries and helpers for the dashboard. No Textual imports here."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path

from .pipeline import priority

ACTIONABLE = ("matched", "scored", "drafted", "approved")
TRACKER_STATUSES = ("approved", "applied", "interview", "offer", "rejected")
APPLIED_STATUSES = ("applied", "interview", "offer", "rejected")
STATUS_FILTERS = ["actionable", "matched", "scored", "drafted", "approved", "applied", "dropped", "all"]
REGION_FILTERS = ["all", "id", "remote-global", "remote-asia", "sea", "asia", "remote-restricted", "us-eu"]
ROLE_FILTERS = ["all", "swe", "gamedev", "data_ml", "gis", "graphics", "iot"]
MAX_BROWSE_ROWS = 1000


def parse_time(s: str | None) -> datetime | None:
    if not s:
        return None
    try:
        t = datetime.fromisoformat(s)
    except ValueError:
        return None
    return t if t.tzinfo else t.replace(tzinfo=timezone.utc)


def days_since(s: str | None) -> int | None:
    t = parse_time(s)
    return None if t is None else max(0, (datetime.now(timezone.utc) - t).days)


def loads_list(s: str | None) -> list:
    try:
        v = json.loads(s or "[]")
    except ValueError:
        return []
    return v if isinstance(v, list) else []


def load_score(row: sqlite3.Row) -> dict:
    try:
        v = json.loads(row["score_json"] or "{}")
    except ValueError:
        return {}
    return v if isinstance(v, dict) else {}


def read_doc(app_dir: str | None, name: str) -> str | None:
    if not app_dir:
        return None
    path = Path(app_dir) / name
    try:
        return path.read_text() if path.exists() else None
    except OSError:
        return None


# ---- Overview ---------------------------------------------------------------

def kpis(db: sqlite3.Connection, min_score: int) -> dict[str, int]:
    by_status = {r["status"]: r["n"] for r in db.execute("SELECT status, COUNT(*) n FROM jobs GROUP BY status")}
    scored_ok = db.execute("SELECT COUNT(*) FROM jobs WHERE status='scored' AND score >= ?", (min_score,)).fetchone()[0]
    companies = db.execute("SELECT COUNT(*) FROM companies WHERE dead=0").fetchone()[0]
    return {
        "matched": by_status.get("matched", 0),
        "scored": scored_ok,
        "drafted": by_status.get("drafted", 0),
        "approved": by_status.get("approved", 0),
        "applied": by_status.get("applied", 0),
        "interview_offer": by_status.get("interview", 0) + by_status.get("offer", 0),
        "companies": companies,
    }


def by_source(db: sqlite3.Connection) -> list[sqlite3.Row]:
    marks = ",".join("?" * len(APPLIED_STATUSES))
    return db.execute(
        f"""SELECT source,
                   COUNT(*) AS matched,
                   SUM(score IS NOT NULL) AS scored,
                   SUM(status IN ({marks})) AS applied
            FROM jobs WHERE status NOT IN ('new', 'dropped')
            GROUP BY source ORDER BY matched DESC""", APPLIED_STATUSES).fetchall()


def follow_ups(db: sqlite3.Connection, days: int) -> list[sqlite3.Row]:
    cutoff = (datetime.now(timezone.utc) - timedelta(days=days)).isoformat()
    return db.execute("SELECT * FROM jobs WHERE status='applied' AND applied_at < ? ORDER BY applied_at",
                      (cutoff,)).fetchall()


# ---- Review / Jobs / Tracker --------------------------------------------------

def review_rows(db: sqlite3.Connection, include_scored: bool, min_score: int) -> list[sqlite3.Row]:
    if include_scored:
        return db.execute(
            """SELECT * FROM jobs WHERE status='drafted' OR (status='scored' AND score >= ?)
               ORDER BY score DESC, id""", (min_score,)).fetchall()
    return db.execute("SELECT * FROM jobs WHERE status='drafted' ORDER BY score DESC, id").fetchall()


def _like(term: str) -> str:
    return "%" + term.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_") + "%"


def browse_rows(db: sqlite3.Connection, cfg: dict, status: str = "actionable", region: str = "all",
                role: str = "all", min_score: int = 0, search: str = "") -> list[sqlite3.Row]:
    where: list[str] = []
    args: dict[str, object] = {}
    statuses = {"actionable": ACTIONABLE, "applied": APPLIED_STATUSES}.get(status, (status,))
    if status != "all":
        names = [f":st{i}" for i in range(len(statuses))]
        where.append(f"status IN ({','.join(names)})")
        args.update({n[1:]: v for n, v in zip(names, statuses)})
    if region != "all":
        where.append("regions LIKE :region ESCAPE '\\'")
        args["region"] = _like(f'"{region}"')
    if role != "all":
        where.append("roles LIKE :role ESCAPE '\\'")
        args["role"] = _like(f'"{role}"')
    if min_score > 0:
        where.append("score >= :min_score")
        args["min_score"] = min_score
    if search.strip():
        where.append("(title LIKE :s ESCAPE '\\' OR company LIKE :s ESCAPE '\\' "
                     "OR location LIKE :s ESCAPE '\\' OR description LIKE :s ESCAPE '\\')")
        args["s"] = _like(search.strip())
    sql = "SELECT * FROM jobs" + (" WHERE " + " AND ".join(where) if where else "")
    rows = db.execute(sql, args).fetchall()
    prio = priority(cfg)
    rows.sort(key=lambda r: (-(r["score"] if r["score"] is not None else -1), prio(r)))
    return rows[:MAX_BROWSE_ROWS]


def tracker_rows(db: sqlite3.Connection) -> list[sqlite3.Row]:
    marks = ",".join("?" * len(TRACKER_STATUSES))
    return db.execute(
        f"""SELECT * FROM jobs WHERE status IN ({marks})
            ORDER BY CASE status WHEN 'approved' THEN 0 ELSE 1 END, applied_at DESC, score DESC""",
        TRACKER_STATUSES).fetchall()
