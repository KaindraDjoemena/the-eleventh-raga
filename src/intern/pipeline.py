"""Pipeline steps used by the CLI: fetch, score, tailor, digest."""

from __future__ import annotations

import json
import re
import sqlite3
import time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime, timedelta, timezone

from . import ats_check, gmail, llm, sources
from .core import (
    APPS_DIR, DATA, Job, get_job, insert_job, load_config, load_master_cv, load_profile, now, safe_error, update_job,
)
from .filter import Filter
from .render import doc_stem, pdf_pages, write_doc


def store(db: sqlite3.Connection, jobs: list[Job], flt: Filter, found_via: str) -> dict:
    """Dedupe, filter, tag, and record discovered companies. Returns counters."""
    c = {"seen": len(jobs), "new": 0, "matched": 0}
    for idx, job in enumerate(jobs, 1):
        for ats, slug in sources.discover(job.url, job.apply_url, job.description):
            db.execute("INSERT OR IGNORE INTO companies (ats, slug, found_via) VALUES (?, ?, ?)",
                       (ats, slug, found_via))
        job_id = insert_job(db, job)
        if job_id is None:
            continue
        c["new"] += 1
        keep, reason, roles, regions = flt.check(job)
        c["matched"] += keep
        db.execute("UPDATE jobs SET status=?, drop_reason=?, roles=?, regions=? WHERE id=?",
                   ("matched" if keep else "dropped", reason, json.dumps(roles), json.dumps(regions), job_id))
        if idx % 200 == 0:
            db.commit()  # release write lock regularly so concurrent readers/writers never time out
    db.commit()
    return c


def _too_soon(db: sqlite3.Connection, scfg: dict) -> bool:
    """True if firecrawl ran within min_interval_hours (protects the monthly credits)."""
    hours = scfg.get("min_interval_hours", 12)
    row = db.execute("SELECT value FROM kv WHERE key='firecrawl_last_fetched'").fetchone()
    if not (hours and row and _iso(row["value"])):
        return False
    return datetime.now(timezone.utc) - datetime.fromisoformat(row["value"]) < timedelta(hours=hours)


def fetch(db: sqlite3.Connection, only: str | None = None, log=print) -> dict:
    cfg = load_config()
    flt = Filter(cfg)
    totals = {"seen": 0, "new": 0, "matched": 0}

    for ats, slugs in (cfg.get("seed_companies") or {}).items():
        for slug in slugs or []:
            db.execute("INSERT OR IGNORE INTO companies (ats, slug, found_via) VALUES (?, ?, 'seed')", (ats, slug))
    db.commit()

    def add(c: dict):
        for k in totals:
            totals[k] += c[k]

    with sources.client() as http:
        for name, fn in sources.KEYWORD_SOURCES.items():
            scfg = cfg["sources"].get(name, {})
            if (only and only != name) or not scfg.get("enabled", True):
                continue
            if name == "firecrawl" and only != name and _too_soon(db, scfg):
                log(f"  {name:<11} skipped: fetched within {scfg.get('min_interval_hours', 12)}h (credit guard)")
                continue
            try:
                c = store(db, fn(http, scfg), flt, name)
                if name == "firecrawl":
                    db.execute("INSERT OR REPLACE INTO kv (key, value) VALUES ('firecrawl_last_fetched', ?)", (now(),))
                    db.commit()
                add(c)
                log(f"  {name:<11} {c['seen']:>5} seen  {c['new']:>4} new  {c['matched']:>3} matched")
            except sources.SkipSource as e:
                log(f"  {name:<11} skipped: {e}")
            except Exception as e:
                log(f"  {name:<11} FAILED: {e.__class__.__name__}: {safe_error(e)}")

        if (not only or only == "gmail") and cfg["sources"].get("gmail", {}).get("enabled", True):
            try:
                c = store(db, gmail.fetch_gmail(db, cfg["sources"].get("gmail", {})), flt, "gmail")
                add(c)
                log(f"  {'gmail':<11} {c['seen']:>5} seen  {c['new']:>4} new  {c['matched']:>3} matched")
            except sources.SkipSource as e:
                log(f"  {'gmail':<11} skipped: {e}")
            except Exception as e:
                log(f"  {'gmail':<11} FAILED: {e.__class__.__name__}: {safe_error(e)}")

        if (not only or only == "ats") and cfg["sources"].get("ats", {}).get("enabled", True):
            companies = db.execute("SELECT ats, slug FROM companies WHERE dead = 0").fetchall()
            ok = failed = 0
            ats_jobs: list[tuple[str, list[Job]]] = []
            with ThreadPoolExecutor(8) as pool:
                futs = {pool.submit(sources.ATS[r["ats"]], http, r["slug"]): (r["ats"], r["slug"]) for r in companies}
                for fut in as_completed(futs):
                    ats, slug = futs[fut]
                    try:
                        ats_jobs.append((f"{ats}:{slug}", fut.result()))
                        db.execute("UPDATE companies SET last_polled=? WHERE ats=? AND slug=?", (now(), ats, slug))
                        ok += 1
                    except Exception as e:
                        failed += 1
                        if "404" in str(e):  # board does not exist (bad slug)
                            db.execute("UPDATE companies SET dead=1 WHERE ats=? AND slug=?", (ats, slug))
            c = {"seen": 0, "new": 0, "matched": 0}
            for via, jobs in ats_jobs:
                for k, v in store(db, jobs, flt, via).items():
                    c[k] += v
            add(c)
            log(f"  {'ats':<11} {c['seen']:>5} seen  {c['new']:>4} new  {c['matched']:>3} matched"
                f"  ({ok} boards ok, {failed} failed)")
    db.commit()
    return totals


def retag(db: sqlite3.Connection) -> dict:
    """Re-run the filter on jobs not yet scored (use after editing config.yaml)."""
    flt = Filter(load_config())
    c = {"checked": 0, "matched": 0}
    for r in db.execute("SELECT * FROM jobs WHERE status IN ('new','matched','dropped')").fetchall():
        job = Job(source=r["source"], title=r["title"], company=r["company"], url=r["url"],
                  location=r["location"] or "", remote=bool(r["remote"]), tags=json.loads(r["tags"] or "[]"))
        keep, reason, roles, regions = flt.check(job)
        c["checked"] += 1
        c["matched"] += keep
        db.execute("UPDATE jobs SET status=?, drop_reason=?, roles=?, regions=? WHERE id=?",
                   ("matched" if keep else "dropped", reason, json.dumps(roles), json.dumps(regions), r["id"]))
    db.commit()
    return c


def priority(cfg: dict):
    """Sort key: preferred regions first, then newest."""
    order = {r: i for i, r in enumerate(cfg.get("region_priority") or [])}

    def key(row):
        ranks = [order.get(r, len(order)) for r in json.loads(row["regions"] or "[]")] or [len(order)]
        return (min(ranks), -(datetime.fromisoformat(row["posted_at"]).timestamp() if _iso(row["posted_at"]) else 0))
    return key


def _iso(s: str | None) -> bool:
    try:
        datetime.fromisoformat(s or "")
        return True
    except ValueError:
        return False


def adjust_score(job, s: llm.Score, bonus: int) -> int:
    final = max(0, min(100, s.score))
    regions = job["regions"]
    if isinstance(regions, str):
        regions = json.loads(regions or "[]")
    if s.eligible and s.remote_open_to_candidate and "id" not in (regions or []):
        final = min(100, final + bonus)
    if not s.eligible:
        final = min(final, 20)
    return final


def score(db: sqlite3.Connection, limit: int | None = None, rescore: bool = False,
          model: str | None = None, batch_size: int | None = None, log=print,
          job_ids: list[int] | None = None) -> int:
    full_cfg = load_config()
    cfg = full_cfg["scoring"]
    profile = load_profile()
    status = "('matched','scored')" if rescore or job_ids else "('matched')"
    rows = db.execute(f"SELECT * FROM jobs WHERE status IN {status}").fetchall()
    if job_ids:  # explicit jobs: no run limit
        rows = sorted((r for r in rows if r["id"] in set(job_ids)), key=priority(full_cfg))
    else:
        rows = sorted(rows, key=priority(full_cfg))[: limit or cfg["max_per_run"]]
    bonus = full_cfg.get("remote_foreign_bonus", 0)
    bsize = batch_size or cfg.get("batch_size", 8)
    scored = 0

    batches = llm.make_batches(rows, bsize)
    for n, chunk in enumerate(batches, 1):
        results: dict[int, llm.Score] = {}
        rate_limited = False
        if len(chunk) > 1:
            try:
                results, meta = llm.score_batch(chunk, profile, model=model)
                log(f"  [batch {len(chunk)} jobs | {meta.model} | {meta.duration_seconds:.1f}s | {meta.total_tokens} tok]")
            except SystemExit:
                raise
            except Exception as e:
                log(f"  batch FAILED ({e.__class__.__name__}: {str(e)[:160]}), retrying one by one")
                if "429" in str(e) or "RESOURCE_EXHAUSTED" in str(e) or "quota" in str(e).lower():
                    log("  Rate limit / quota hit. Stopping this run.")
                    break

        for job in chunk:
            s = results.get(job["id"])
            if s is None:
                try:
                    s = llm.score(job, profile, model=model)
                except SystemExit:
                    raise
                except Exception as e:
                    log(f"  #{job['id']} FAILED: {e.__class__.__name__}: {str(e)[:200]}")
                    if "429" in str(e) or "RESOURCE_EXHAUSTED" in str(e) or "quota" in str(e).lower():
                        log("  Rate limit / quota hit. Stopping this run.")
                        rate_limited = True
                        break
                    continue
            final = adjust_score(job, s, bonus)
            update_job(db, job["id"], status="scored", score=final, score_json=s.model_dump_json())
            scored += 1
            log(f"  #{job['id']:<5} {final:>3}  {job['title'][:55]} @ {job['company'][:25]}")
        if rate_limited:
            break
        if n < len(batches) and cfg.get("delay_seconds", 0):
            time.sleep(cfg["delay_seconds"])
    return scored


def fact_issues(app_dir: str | Path | None) -> list[str]:
    """Unsupported claims listed in <app_dir>/fact_check.md. Empty list means none (or no file)."""
    if not app_dir:
        return []
    path = Path(app_dir) / "fact_check.md"
    if not path.exists():
        return []
    text = path.read_text().strip()
    if not text or text.startswith("No unsupported claims found."):
        return []
    items = [ln[2:].strip() for ln in text.splitlines() if ln.startswith("- ")]
    return items or [text]


def slugify(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")[:40]


def screen_result(row) -> dict:
    """The saved eligibility check of a job: verdict, quote, reason. Empty if it has none."""
    return (json.loads(row["score_json"]) if row["score_json"] else {}).get("screen") or {}


def screen(db: sqlite3.Connection, job_id: int, profile: dict, log=print) -> bool:
    """Check the full posting for hard blockers. Saves the result. False = the job is blocked."""
    job = get_job(db, job_id)
    s = llm.screen(job, profile)
    data = json.loads(job["score_json"]) if job["score_json"] else {}
    old_score = (data.get("screen") or {}).get("old_score", job["score"])
    data["screen"] = {**s.model_dump(), "old_score": old_score}
    fields = {"score": old_score}
    if s.verdict == "blocked":
        if job["status"] in ("matched", "scored"):  # same rule as in scoring: not eligible means 20 or less
            fields = {"score": min(old_score or 0, 20), "status": "scored"}
        log(f"  #{job_id} NOT ELIGIBLE: {s.reason}\n      posting says: \"{s.quote}\"")
    elif s.verdict == "unclear":
        log(f"  #{job_id} check this yourself: {s.reason}")
    update_job(db, job_id, score_json=json.dumps(data, ensure_ascii=False), **fields)
    return s.verdict != "blocked"


UNCHECKED = "The fact-check of this text did not finish. Run `intern fit <id>` to check it."


def mark_unchecked(db: sqlite3.Connection, job_id: int, out: Path) -> None:
    """Call this BEFORE new LLM text is written. If a later step fails, the draft cannot stay approved."""
    write_fact_check(out, [UNCHECKED])
    if get_job(db, job_id)["status"] == "approved":
        update_job(db, job_id, status="drafted")


def write_cv(job, out: Path, name: str, cv_md: str, log=print, before_change=lambda: None) -> tuple[Path, str]:
    """Write the CV on one page: smaller text first, then a shorter text. Returns (upload file, final Markdown).
    before_change runs before a shortened text replaces the CV."""
    render = lambda md: write_doc(md, out, "cv", f"{name} - CV", file_stem=doc_stem(name, job["title"], "cv"), one_page=True)
    path = render(cv_md)
    limit = llm.CV_WORDS
    for _ in range(2):
        if (pdf_pages(path) or 1) <= 1:
            break
        short = llm.shorten_cv(cv_md, job, limit)
        limit -= 60
        if added := llm.new_numbers(cv_md, short):
            log(f"  #{job['id']} shorter CV refused: it changed numbers ({', '.join(added)})")
            continue
        before_change()
        cv_md, path = short, render(short)
    if (pdf_pages(path) or 1) > 1:
        log(f"  #{job['id']} the CV is still longer than one page. Shorten cv.md, then run `intern fit {job['id']}`.")
    return path, cv_md


def write_fact_check(out: Path, issues: list[str]) -> None:
    (out / "fact_check.md").write_text(
        "No unsupported claims found.\n" if not issues else
        "# Check these claims before sending\n\n" + "\n".join(f"- {x}" for x in issues))


def fit(db: sqlite3.Connection, job_id: int, log=print) -> str:
    """Rebuild the documents of a draft from its Markdown files, with the CV on one page.
    Returns 'same text' or 'shortened'. A shortened CV is checked again and needs a new review."""
    job = get_job(db, job_id)
    if job["status"] not in ("drafted", "approved") or not job["app_dir"]:
        raise SystemExit(f"#{job_id} has no draft that you can still change (status: {job['status']}).")
    out, profile = Path(job["app_dir"]), load_profile()
    name = profile.get("name", "CV")
    before = (out / "cv.md").read_text()
    letter = (out / "cover_letter.md").read_text()
    unchecked = UNCHECKED in fact_issues(out)  # an earlier run stopped before the check

    def changing() -> None:
        mark_unchecked(db, job_id, out)
        if not (out / "cv.long.md").exists():
            (out / "cv.long.md").write_text(before)
    cv, after = write_cv(job, out, name, before, log, changing)
    write_doc(letter, out, "cover_letter", f"{name} - Cover letter", file_stem=doc_stem(name, job["title"], "cover_letter"))
    (out / "ats_check.md").write_text(ats_check.format_ats_report(ats_check.ats_check(job, profile, after, cv)))
    if after == before and not unchecked:
        return "same text"
    answers = (out / "form_answers.md").read_text() if (out / "form_answers.md").exists() else ""
    draft = llm.Draft(cv_markdown=after, cover_letter_markdown=letter,
                      form_answers=[llm.QA(question="All form answers", answer=answers)])
    write_fact_check(out, llm.fact_check(draft, profile, load_master_cv(), job=job))
    update_job(db, job_id, status="drafted")
    return "shortened" if after != before else "same text, now checked"


def tailor(db: sqlite3.Connection, job_id: int, model: str | None = None, log=print, force: bool = False) -> bool:
    """Draft documents for one job. Returns False if the eligibility check blocks it (force skips the check)."""
    job = get_job(db, job_id)
    profile = load_profile()
    seen = screen_result(job)
    if force:
        if seen.get("verdict") == "blocked":
            update_job(db, job_id, score=seen.get("old_score"))
    elif seen.get("verdict") not in ("ok", "unclear") and not screen(db, job_id, profile, log):
        return False
    job = get_job(db, job_id)
    master = load_master_cv()
    out = APPS_DIR / f"{job_id:05d}-{slugify(job['company'])}-{slugify(job['title'])}"
    out.mkdir(parents=True, exist_ok=True)

    draft = llm.tailor(job, profile, master, model=model)
    mark_unchecked(db, job_id, out)
    name = profile.get("name", "CV")
    cv, draft.cv_markdown = write_cv(job, out, name, draft.cv_markdown, log)
    issues = llm.fact_check(draft, profile, master, job=job)  # after shortening: check what you send
    write_doc(draft.cover_letter_markdown, out, "cover_letter", f"{name} - Cover letter",
              file_stem=doc_stem(name, job["title"], "cover_letter"))
    (out / "form_answers.md").write_text("\n\n".join(f"**{qa.question}**\n{qa.answer}" for qa in draft.form_answers))
    score_block = f"Score: {job['score']}\n\n```json\n{job['score_json']}\n```\n\n" if job["score_json"] else ""
    (out / "job.md").write_text(
        f"# {job['title']} @ {job['company']}\n\n{job['location']} · {job['url']}\n\n"
        f"{score_block}{job['description'] or ''}")
    write_fact_check(out, issues)
    ats_res = ats_check.ats_check(job, profile, draft.cv_markdown, cv)
    (out / "ats_check.md").write_text(ats_check.format_ats_report(ats_res))
    update_job(db, job_id, status="drafted", app_dir=str(out))  # never touch user notes
    dropped_note = f", {len(ats_res['dropped_skills'])} dropped skills" if ats_res["dropped_skills"] else ""
    log(f"  #{job_id} drafted -> {out}  (upload: {cv.name}{', ' + str(len(issues)) + ' FACT ISSUES' if issues else ''}{dropped_note})")
    return True


def tailor_top(db: sqlite3.Connection, n: int, model: str | None = None, log=print) -> int:
    min_score = load_config()["scoring"]["min_score_to_tailor"]
    rows = db.execute("SELECT id FROM jobs WHERE status='scored' AND score >= ? ORDER BY score DESC",
                      (min_score,)).fetchall()
    drafted = failed = 0
    for r in rows:
        if drafted + failed >= n:  # a blocked job does not count: the next best job takes its place
            break
        try:
            drafted += tailor(db, r["id"], model=model, log=log) is not False
        except Exception as e:
            failed += 1
            log(f"  #{r['id']} FAILED: {e.__class__.__name__}: {str(e)[:200]}")
    return drafted


def digest(db: sqlite3.Connection, days: int = 1, limit: int = 100) -> tuple[str, object]:
    cfg = load_config()
    prio = priority(cfg)
    since = (datetime.now(timezone.utc) - timedelta(days=days)).isoformat(timespec="seconds")
    rows = db.execute(
        "SELECT * FROM jobs WHERE created_at >= ? AND status NOT IN ('dropped','new')", (since,),
    ).fetchall()
    rows = sorted(rows, key=lambda r: (r["score"] is None, -(r["score"] or 0), prio(r)))
    shown = rows[:limit] if limit else rows
    summary = f"{len(rows)} new matching postings" + (f" (showing top {len(shown)})." if len(shown) < len(rows) else ".")
    lines = [f"# Internship digest {date.today()} (last {days} day(s))", "", summary, ""]
    lines += ["| id | score | role | company | location | regions | status |",
              "|---|---|---|---|---|---|---|"]
    for r in shown:
        regions = ", ".join(json.loads(r["regions"] or "[]"))
        roles = ", ".join(json.loads(r["roles"] or "[]"))
        lines.append(f"| {r['id']} | {r['score'] if r['score'] is not None else '-'} | "
                     f"[{r['title'][:60].replace('|', '/')}]({r['url']}) ({roles}) | {r['company'][:30]} | "
                     f"{(r['location'] or '')[:40].replace('|', '/')} | {regions} | {r['status']} |")
    text = "\n".join(lines) + "\n"
    out = DATA / f"digest-{date.today()}.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text)
    return text, out
