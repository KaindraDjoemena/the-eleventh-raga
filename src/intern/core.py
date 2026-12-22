"""Paths, config, the Job record, and the SQLite store."""

from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit

import httpx
import yaml
from dotenv import load_dotenv

def _find_root() -> Path:
    if os.environ.get("INTERN_HOME"):
        return Path(os.environ["INTERN_HOME"])
    for p in [Path.cwd(), *Path.cwd().parents]:
        if (p / "config.yaml").exists():
            return p
    return Path(__file__).resolve().parents[2]  # the repo this package lives in


ROOT = _find_root()
DATA = ROOT / "data"
BENCH_DIR = ROOT / "benchmark"
PROFILE_DIR = ROOT / "profile"
PROMPTS_DIR = ROOT / "prompts"
APPS_DIR = DATA / "applications"

load_dotenv(ROOT / ".env")


def env(name: str) -> str:
    return os.environ.get(name, "").strip()


SECRET_KEYS = ("GEMINI_API_KEY", "ADZUNA_APP_ID", "ADZUNA_APP_KEY", "JOOBLE_API_KEY",
               "FIRECRAWL_API_KEY", "GMAIL_EMAIL", "GMAIL_APP_PASSWORD")


def is_web_url(url: str | None) -> bool:
    """True only for http(s) URLs with a host. Postings are untrusted, so check before opening one."""
    try:
        parts = urlsplit(url or "")
        return parts.scheme in ("http", "https") and bool(parts.hostname)
    except ValueError:
        return False


def safe_error(e: Exception) -> str:
    """Error text for logs. Some APIs put the key in the URL, so never print URLs or key values."""
    if isinstance(e, httpx.HTTPStatusError):
        return f"HTTP {e.response.status_code} from {e.request.url.host}"
    text = str(e)
    for key in SECRET_KEYS:
        if value := env(key):
            text = text.replace(value, "***")
    return text


def load_config() -> dict:
    return yaml.safe_load((ROOT / "config.yaml").read_text())


def load_profile() -> dict:
    path = PROFILE_DIR / "profile.yaml"
    if not path.exists():
        raise SystemExit("profile/profile.yaml not found. Run `intern init` and fill it in.")
    return yaml.safe_load(path.read_text())


def load_master_cv() -> str:
    path = PROFILE_DIR / "master_cv.md"
    if not path.exists():
        raise SystemExit("profile/master_cv.md not found. Run `intern init` and fill it in.")
    return path.read_text()


def load_score_prompt(path: Path | None = None) -> str:
    p = path or PROMPTS_DIR / "score_system.txt"  # your private tuned prompt (git-ignored)
    if path is None and not p.exists():
        p = PROMPTS_DIR / "score_system.example.txt"  # generic default
    if not p.exists():
        raise SystemExit(f"Score prompt not found: {p}")
    return p.read_text().strip()


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", (s or "").lower()).strip()


@dataclass
class Job:
    source: str
    title: str
    company: str
    url: str
    location: str = ""
    remote: bool = False
    description: str = ""
    apply_url: str = ""
    posted_at: str = ""
    tags: list[str] = field(default_factory=list)

    def __post_init__(self):
        self.title = (self.title or "").strip(" '\"\t\n")
        self.company = (self.company or "").strip(" '\"\t\n") or "?"
        self.tags = [t for t in self.tags if t]
    @property
    def key(self) -> str:
        raw = f"{norm(self.company)}|{norm(self.title)}|{norm(self.location)}"
        return hashlib.sha1(raw.encode()).hexdigest()[:16]


# Status flow: new -> matched | dropped -> scored -> drafted -> approved -> applied
#              -> interview -> offer | rejected ; any -> skipped
STATUSES = ["new", "matched", "dropped", "scored", "drafted", "approved", "applied",
            "interview", "offer", "rejected", "skipped"]

SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
    id INTEGER PRIMARY KEY,
    key TEXT UNIQUE NOT NULL,
    source TEXT, title TEXT, company TEXT, location TEXT, remote INTEGER,
    url TEXT, apply_url TEXT, description TEXT, posted_at TEXT, tags TEXT,
    roles TEXT, regions TEXT, drop_reason TEXT,
    status TEXT NOT NULL DEFAULT 'new',
    score INTEGER, score_json TEXT, app_dir TEXT, notes TEXT,
    created_at TEXT, updated_at TEXT, applied_at TEXT
);
CREATE TABLE IF NOT EXISTS companies (
    ats TEXT NOT NULL, slug TEXT NOT NULL, name TEXT, found_via TEXT,
    last_polled TEXT, dead INTEGER DEFAULT 0,
    PRIMARY KEY (ats, slug)
);
CREATE TABLE IF NOT EXISTS seen_emails (
    message_id TEXT PRIMARY KEY,
    subject TEXT,
    processed_at TEXT
);
CREATE TABLE IF NOT EXISTS kv (key TEXT PRIMARY KEY, value TEXT);
CREATE INDEX IF NOT EXISTS jobs_status ON jobs(status);
"""


def connect(path: Path | None = None) -> sqlite3.Connection:
    path = path or DATA / "jobs.db"
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path, timeout=30)
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA busy_timeout=30000")
    tables = {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    if not {"jobs", "companies", "seen_emails", "kv"} <= tables:
        db.execute("PRAGMA journal_mode=WAL")
        db.executescript(SCHEMA)
    return db


def insert_job(db: sqlite3.Connection, job: Job) -> int | None:
    """Insert if unseen. Returns the new row id, or None for duplicates."""
    d = asdict(job)
    d["tags"] = json.dumps(job.tags)
    d["remote"] = int(job.remote)
    cur = db.execute(
        """INSERT OR IGNORE INTO jobs (key, source, title, company, location, remote, url,
           apply_url, description, posted_at, tags, created_at, updated_at)
           VALUES (:key, :source, :title, :company, :location, :remote, :url, :apply_url,
           :description, :posted_at, :tags, :ts, :ts)""",
        {**d, "key": job.key, "ts": now()},
    )
    return cur.lastrowid if cur.rowcount else None


def update_job(db: sqlite3.Connection, job_id: int, **fields) -> None:
    fields["updated_at"] = now()
    cols = ", ".join(f"{k} = :{k}" for k in fields)
    db.execute(f"UPDATE jobs SET {cols} WHERE id = :id", {**fields, "id": job_id})
    db.commit()


def get_job(db: sqlite3.Connection, job_id: int) -> sqlite3.Row:
    row = db.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
    if not row:
        raise SystemExit(f"No job with id {job_id}.")
    return row
