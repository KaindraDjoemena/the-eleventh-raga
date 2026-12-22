"""`intern` command line."""

from __future__ import annotations

import json
import shutil
import subprocess
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional

import typer

from . import models, optimize, pipeline
from .render import find_upload
from .core import DATA, PROFILE_DIR, PROMPTS_DIR, ROOT, STATUSES, connect, get_job, load_config, load_profile, now, safe_error, update_job

app = typer.Typer(help="Autonomous internship search -> apply pipeline.", no_args_is_help=True)
companies_app = typer.Typer(help="Manage ATS companies polled by `fetch`.")
bench_app = typer.Typer(help="Survey ground truth, model benchmark, and prompt optimization loop.")
app.add_typer(companies_app, name="companies")
app.add_typer(bench_app, name="bench")
models_app = typer.Typer(help="Choose the LLM backend and model for each step.", no_args_is_help=True)
app.add_typer(models_app, name="models")


@app.command()
def init():
    """Create .env, profile files and the data folder (never overwrites)."""
    pairs = [(ROOT / ".env.example", ROOT / ".env"),
             (PROFILE_DIR / "profile.example.yaml", PROFILE_DIR / "profile.yaml"),
             (PROFILE_DIR / "master_cv.example.md", PROFILE_DIR / "master_cv.md")]
    for src, dst in pairs:
        if dst.exists():
            typer.echo(f"  exists   {dst.relative_to(ROOT)}")
        else:
            shutil.copy(src, dst)
            typer.echo(f"  created  {dst.relative_to(ROOT)}")
    connect().close()
    typer.echo("Next: fill in .env, profile/profile.yaml and profile/master_cv.md, then run `intern fetch`.")


@app.command()
def fetch(source: Optional[str] = typer.Option(None, help="Only this source (e.g. remotive, ats).")):
    """Pull postings from all sources, dedupe, filter, discover companies."""
    db = connect()
    t = pipeline.fetch(db, source, log=typer.echo)
    typer.echo(f"Total: {t['seen']} seen, {t['new']} new, {t['matched']} matched.")


@app.command()
def retag():
    """Re-run the filter on unscored jobs after you edit config.yaml."""
    c = pipeline.retag(connect())
    typer.echo(f"Checked {c['checked']}, matched {c['matched']}.")


@app.command("list")
def list_(status: str = typer.Option("matched,scored,drafted,approved", help="Comma-separated statuses or 'all'."),
          min_score: int = typer.Option(0), role: Optional[str] = None, region: Optional[str] = None,
          limit: int = 50):
    """List jobs."""
    db = connect()
    q, args = "SELECT * FROM jobs WHERE COALESCE(score, 0) >= ?", [min_score]
    if status != "all":
        sts = status.split(",")
        q += f" AND status IN ({','.join('?' * len(sts))})"
        args += sts
    if role:
        q += " AND roles LIKE ?"
        args.append(f'%"{role}"%')
    if region:
        q += " AND regions LIKE ?"
        args.append(f'%"{region}"%')
    prio = pipeline.priority(load_config())
    rows = sorted(db.execute(q, args).fetchall(),
                  key=lambda r: (r["score"] is None, -(r["score"] or 0), prio(r)))[:limit]
    for r in rows:
        score = r["score"] if r["score"] is not None else "-"
        typer.echo(f"{r['id']:>5} {str(score):>3} {r['status']:<9} {r['title'][:50]:<50} "
                   f"{r['company'][:22]:<22} {', '.join(json.loads(r['regions'] or '[]'))}")


@app.command()
def show(job_id: int):
    """Show one job in full."""
    r = get_job(connect(), job_id)
    typer.echo(f"#{r['id']} {r['title']} @ {r['company']}  [{r['status']}]")
    typer.echo(f"{r['location']}  remote={bool(r['remote'])}  source={r['source']}")
    typer.echo(f"roles={r['roles']} regions={r['regions']}")
    typer.echo(f"url: {r['url']}" + (f"\napply: {r['apply_url']}" if r["apply_url"] else ""))
    if r["drop_reason"]:
        typer.echo(f"dropped: {r['drop_reason']}")
    if r["score_json"]:
        s = json.loads(r["score_json"])
        if "summary" in s:
            typer.echo(f"\nscore {r['score']}  eligible={s['eligible']}  {s['eligibility_notes']}")
            typer.echo(f"summary: {s['summary']}\nmatched: {', '.join(s['matched_skills'])}")
            typer.echo(f"gaps: {', '.join(s['gaps'])}\nred flags: {', '.join(s['red_flags']) or '-'}")
        if c := s.get("screen"):
            typer.echo(f"eligibility check: {c['verdict']}  {c['reason']}" + (f'\n  posting says: "{c["quote"]}"' if c["quote"] else ""))
    if r["app_dir"]:
        typer.echo(f"\nfiles: {r['app_dir']}")
    typer.echo(f"\n{(r['description'] or '')[:3000]}")


@app.command()
def score(limit: Optional[int] = None, rescore: bool = False,
          model: Optional[str] = typer.Option(None, help="Use this model for one run (see `intern models list`)."),
          batch_size: Optional[int] = typer.Option(None, help="Postings per LLM call.")):
    """LLM-score matched jobs against your profile."""
    n = pipeline.score(connect(), limit, rescore, model=model, batch_size=batch_size, log=typer.echo)
    typer.echo(f"Scored {n} job(s).")


@app.command()
def tailor(job_id: Optional[int] = typer.Argument(None),
           top: int = typer.Option(0, help="Tailor the N best scored jobs."),
           model: Optional[str] = typer.Option(None, help="Use this model for one run (see `intern models list`)."),
           force: bool = typer.Option(False, "--force", help="Skip the eligibility check (one job only).")):
    """Check eligibility, then write a tailored CV + cover letter for one job, or the top N."""
    db = connect()
    if job_id:
        if not pipeline.tailor(db, job_id, model=model, log=typer.echo, force=force):
            typer.echo(f"No draft. To draft it anyway: intern tailor {job_id} --force")
    else:
        n = pipeline.tailor_top(db, top or 5, model=model, log=typer.echo)
        typer.echo(f"Drafted {n} application(s).")


@app.command()
def fit(job_id: Optional[int] = typer.Argument(None),
        all_: bool = typer.Option(False, "--all", help="Every drafted and approved job.")):
    """Rebuild the PDFs from cv.md and cover_letter.md, with the CV on one page. Use it after you edit them."""
    db = connect()
    if not job_id and not all_:
        raise typer.BadParameter("give a job id, or --all")
    ids = [job_id] if job_id else [r["id"] for r in db.execute(
        "SELECT id FROM jobs WHERE status IN ('drafted','approved') AND app_dir IS NOT NULL ORDER BY score DESC")]
    for i in ids:
        result = pipeline.fit(db, i, log=typer.echo)
        typer.echo(f"#{i} {result}" + (" and checked again. Review it: status is now 'drafted'." if result == "shortened" else ""))


@app.command()
def review():
    """Go through drafted applications: approve, reject or skip."""
    db = connect()
    rows = db.execute("SELECT * FROM jobs WHERE status='drafted' ORDER BY score DESC").fetchall()
    if not rows:
        typer.echo("Nothing to review. Run `intern tailor --top 5` first.")
    for r in rows:
        s = json.loads(r["score_json"] or "{}")
        typer.echo(f"\n#{r['id']}  {r['score']}  {r['title']} @ {r['company']}\n  {r['location']}\n  {r['url']}")
        typer.echo(f"  {s.get('summary', '')}\n  gaps: {', '.join(s.get('gaps', []))}")
        issues = pipeline.fact_issues(r["app_dir"])
        if issues:
            typer.echo(f"  !! {len(issues)} fact-check issue(s) - read {Path(r['app_dir']) / 'fact_check.md'}")
        if pipeline.screen_result(r).get("verdict") in ("unclear", "blocked"):
            typer.echo(f"  !! eligibility: {pipeline.screen_result(r)['reason']}")
        if r["notes"]:
            typer.echo(f"  notes: {r['notes']}")
        typer.echo(f"  files: {r['app_dir']}")
        while True:
            a = typer.prompt("  [a]pprove [r]eject [o]pen folder [s]kip [q]uit", default="s").lower()[:1]
            if a == "o":
                subprocess.run(["xdg-open", r["app_dir"]], check=False)
                continue
            break
        if a == "q":
            return
        if a in "ar":
            update_job(db, r["id"], status="approved" if a == "a" else "skipped")


@app.command()
def dash():
    """Open the interactive terminal dashboard (same as `intern-dash`)."""
    from .dash import main
    main()


@app.command()
def apply(job_id: Optional[int] = typer.Argument(None)):
    """Open approved applications in a browser, pre-filled. You click Submit."""
    from .submit import assisted_apply
    db = connect()
    rows = [get_job(db, job_id)] if job_id else db.execute(
        "SELECT * FROM jobs WHERE status='approved' ORDER BY score DESC").fetchall()
    if not rows:
        typer.echo("No approved applications. Run `intern review` first.")
    profile = load_profile()
    for r in rows:
        if not r["app_dir"]:
            typer.echo(f"#{r['id']} has no drafted documents. Run `intern tailor {r['id']}`.")
            continue
        d = Path(r["app_dir"])
        cv = find_upload(d, "cv")
        typer.echo(f"\n#{r['id']} {r['title']} @ {r['company']}")
        result = assisted_apply(r["apply_url"] or r["url"], profile, cv, d / "cover_letter.md")
        if result == "applied":
            update_job(db, r["id"], status="applied", applied_at=now())
        elif result == "skipped":
            update_job(db, r["id"], status="skipped")


@app.command()
def mark(job_id: int, status: str):
    """Set a job status by hand (e.g. interview, offer, rejected, applied)."""
    if status not in STATUSES:
        raise typer.BadParameter(f"status must be one of {STATUSES}")
    extra = {"applied_at": now()} if status == "applied" else {}
    update_job(connect(), job_id, status=status, **extra)
    typer.echo(f"#{job_id} -> {status}")


@app.command()
def digest(days: int = 1, limit: int = 100):
    """Markdown report of recent matches (also saved to data/)."""
    text, out = pipeline.digest(connect(), days, limit)
    typer.echo(text)
    typer.echo(f"Saved to {out}")


@app.command()
def run(tailor_top: int = typer.Option(5, help="Draft documents for this many top jobs.")):
    """Daily non-interactive run: fetch -> score -> tailor -> digest. Use from cron."""
    db = connect()
    typer.echo(f"[{now()}] fetch")
    pipeline.fetch(db, log=typer.echo)
    try:
        typer.echo("score")
        pipeline.score(db, log=typer.echo)
        if tailor_top:
            typer.echo("tailor")
            pipeline.tailor_top(db, tailor_top, log=typer.echo)
    except SystemExit as e:  # no Gemini key yet: still produce the digest
        typer.echo(f"  LLM steps skipped: {e}")
    _, out = pipeline.digest(db)
    typer.echo(f"Digest written to {out}")


@app.command()
def stats():
    """Counts per status and source, plus follow-ups due."""
    db = connect()
    typer.echo("By status:")
    for r in db.execute("SELECT status, COUNT(*) n FROM jobs GROUP BY status ORDER BY n DESC"):
        typer.echo(f"  {r['status']:<10} {r['n']}")
    typer.echo("Matched by source:")
    for r in db.execute("SELECT source, COUNT(*) n FROM jobs WHERE status != 'dropped' GROUP BY source ORDER BY n DESC"):
        typer.echo(f"  {r['source']:<11} {r['n']}")
    n = db.execute("SELECT COUNT(*) FROM companies WHERE dead=0").fetchone()[0]
    typer.echo(f"Companies polled: {n}")
    days = load_config().get("follow_up_days", 10)
    cutoff = (datetime.now(timezone.utc) - timedelta(days=days)).isoformat()
    due = db.execute("SELECT * FROM jobs WHERE status='applied' AND applied_at < ?", (cutoff,)).fetchall()
    if due:
        typer.echo(f"Follow up (applied > {days} days ago, no reply):")
        for r in due:
            typer.echo(f"  #{r['id']} {r['title']} @ {r['company']} (applied {r['applied_at'][:10]})")


@companies_app.command("list")
def companies_list():
    for r in connect().execute("SELECT * FROM companies ORDER BY ats, slug"):
        typer.echo(f"{r['ats']:<10} {r['slug']:<30} via={r['found_via']} {'DEAD' if r['dead'] else ''}")


@companies_app.command("add")
def companies_add(ats: str, slug: str):
    """Add a company board, e.g. `intern companies add greenhouse discord`."""
    db = connect()
    db.execute("INSERT OR IGNORE INTO companies (ats, slug, found_via) VALUES (?, ?, 'manual')", (ats, slug))
    db.commit()
    typer.echo(f"Added {ats}:{slug}")


# ---------- LLM settings ----------

@models_app.command("list")
def models_list():
    """Show the backend and model of each step, and check that each model still exists."""
    cfg = models.load()
    steps = {s: models.resolve(s) for s in cfg["steps"]}
    listed = {b: models.available(b) for b in {b for b, _ in steps.values()}}
    for step, (backend, model) in steps.items():
        typer.echo(f"{step:<9} {backend:<10} {model or '(default)':<28} "
                   f"{models.status(backend, model, listed[backend]):<16} {models.STEPS[step]}")
    typer.echo(f"\nBackends: {', '.join(cfg['backends'])}. Change a step: intern models set <step> <backend> [model]")


@models_app.command("available")
def models_available(backend: str):
    """List the models that a backend offers now."""
    names, live = models.available(backend)
    typer.echo("\n".join(names) or "No list available. Check the vendor's documentation.")
    if names and not live:
        typer.echo("(from the settings files, not checked with the vendor)")


@models_app.command("set")
def models_set(step: str = typer.Argument(..., help="A step from `intern models list`, or 'all'."),
               backend: str = typer.Argument(...),
               model: str = typer.Argument("", help="Empty = the backend's default model.")):
    """Set the backend and model of one step, or of all steps."""
    names, live = models.available(backend)
    if model and live and model not in names:
        raise typer.BadParameter(f"{backend} does not offer {model!r}. Available: {', '.join(names)}")
    for s in (models.STEPS if step == "all" else [step]):
        models.set_step(s, backend, model)
        typer.echo(f"{s} -> {backend} {model or '(default)'}")


@models_app.command("test")
def models_test(step: str = typer.Argument("score")):
    """Make one very small LLM call with the settings of a step."""
    from . import llm
    if step not in models.STEPS:
        raise typer.BadParameter(f"step must be one of {', '.join(models.STEPS)}")
    try:
        _, meta = llm.ask("This is a connection test. Return an empty list.", llm.FactCheck, role=step, timeout=60)
    except Exception as e:
        typer.echo(f"FAILED: {safe_error(e)}")
        raise typer.Exit(1)
    typer.echo(f"OK: {meta.backend} {meta.model} ({meta.duration_seconds:.1f}s)")


# ---------- Benchmark & Prompt Optimization ----------

@bench_app.command("sample")
def bench_sample(real: int = typer.Option(20, help="Number of real postings to sample from jobs.db."),
                 file: Path = typer.Option(optimize.BENCH_DEFAULT, help="Output JSON file."),
                 seed: int = 42):
    """Create a stratified benchmark set (real postings + 6 edge-case traps)."""
    items = optimize.sample_bench_set(connect(), n_real=real, out_path=file, seed=seed)
    n_train = sum(1 for x in items if x["split"] == "train")
    n_val = sum(1 for x in items if x["split"] == "val")
    typer.echo(f"Wrote {len(items)} jobs ({n_train} train / {n_val} val, incl. {len(optimize.SYNTHETIC_JOBS)} edge-case traps) -> {file}")
    typer.echo("Next: run `intern bench survey` to label them (yes / maybe / no).")


@bench_app.command("survey")
def bench_survey(file: Path = typer.Option(optimize.BENCH_DEFAULT),
                 relabel: bool = typer.Option(False, help="Also review already-labeled jobs.")):
    """Interactive ground-truth survey: label each posting yes / maybe / no + eligible."""
    items = optimize.load_bench_set(file)
    total = len(items)
    done = sum(1 for x in items if x.get("truth"))
    typer.echo(f"Survey: {done}/{total} labeled. Progress saves after every job.")
    for idx, j in enumerate(items, 1):
        if j.get("truth") and not relabel:
            continue
        tag = " [SYNTHETIC TRAP]" if j.get("synthetic") else ""
        typer.echo(f"\n[{idx}/{total}] #{j['id']} {j['title']} @ {j['company']}{tag}")
        typer.echo(f"  Location: {j['location']}  remote={j['remote']}  regions={j.get('regions')}  roles={j.get('roles')}")
        typer.echo(f"  URL: {j['url']}")
        if j.get("truth"):
            typer.echo(f"  Current label: {j['truth']}")
        desc = j.get("description") or "(no description)"
        typer.echo("\n" + desc[:1600] + ("\n... [press f for full text]" if len(desc) > 1600 else ""))
        while True:
            ans = typer.prompt("\nWant to apply? [y]es / [m]aybe / [n]o / [f]ull / [s]kip / [q]uit", default="s").strip().lower()[:1]
            if ans == "f":
                typer.echo("\n" + desc)
                continue
            break
        if ans == "q":
            break
        if ans not in ("y", "m", "n"):
            continue
        want = {"y": "yes", "m": "maybe", "n": "no"}[ans]
        elig_default = "n" if want == "no" else "y"
        elig = typer.prompt("Are you eligible? [y/n]", default=elig_default).strip().lower().startswith("y")
        why = typer.prompt("Short reason (optional, helps optimizer)", default="").strip()
        j["truth"] = {"want": want, "eligible": elig, "why": why, "source": "human"}
        optimize.save_bench_set(items, file)
    done = sum(1 for x in items if x.get("truth"))
    typer.echo(f"\nSaved. {done}/{total} jobs labeled in {file}.")


@bench_app.command("prelabel")
def bench_prelabel(file: Path = typer.Option(optimize.BENCH_DEFAULT),
                   model: Optional[str] = typer.Option(None, help="Optional Claude model alias.")):
    """Optional: use `claude -p` to draft labels, then review them with `intern bench survey --relabel`."""
    n = optimize.prelabel_with_claude(file, model=model, log=typer.echo)
    typer.echo(f"Pre-labeled {n} job(s). Review with `intern bench survey --relabel`.")


@bench_app.command("import-reviews")
def bench_import_reviews(file: Path = typer.Option(optimize.BENCH_DEFAULT)):
    """Import real `intern review` decisions (approved/applied vs skipped) into your benchmark set."""
    n = optimize.import_reviews(connect(), file)
    typer.echo(f"Imported {n} review decision(s) into {file}.")


@bench_app.command("score")
def bench_score(file: Path = typer.Option(optimize.BENCH_DEFAULT),
                models: Optional[str] = typer.Option(None, help="Comma-separated models or backend:model (default: `benchmark` in models.yaml)."),
                batch_size: int = 8,
                workers: int = typer.Option(3, help="Parallel model evaluations."),
                include_claude: bool = typer.Option(False, help="Also include `claude -p` as a reference row."),
                prompt: Optional[Path] = typer.Option(None, help="Custom system prompt file.")):
    """Compare models on your labeled survey set."""
    mlist = [m.strip() for m in models.split(",") if m.strip()] if models else None
    out_dir = optimize.benchmark_score_models(
        file, models=mlist, batch_size=batch_size, include_claude=include_claude,
        prompt_path=prompt, workers=workers, log=typer.echo,
    )
    typer.echo("\n" + (out_dir / "report.md").read_text())
    typer.echo(f"Full results saved to {out_dir}")


@bench_app.command("optimize")
def bench_optimize(file: Path = typer.Option(optimize.BENCH_DEFAULT),
                   model: Optional[str] = typer.Option(None, help="Model or backend:model to tune (default: the score step)."),
                   optimizer: Optional[str] = typer.Option(None, help="Optimizer backend (default: the optimize step)."),
                   optimizer_model: Optional[str] = typer.Option(None, help="Override optimizer model."),
                   iters: int = typer.Option(4, help="Number of optimization iterations."),
                   batch_size: int = 8,
                   claude_ref: bool = typer.Option(True, help="Run a Claude reference baseline on iter 0."),
                   apply_best: bool = typer.Option(False, "--apply", help="Overwrite prompts/score_system.txt with the best prompt.")):
    """Iteratively tune prompts/score_system.txt to minimize error on your survey."""
    out_dir = optimize.optimize_prompt(
        file, model=model, optimizer=optimizer, optimizer_model=optimizer_model,
        iters=iters, batch_size=batch_size, claude_ref=claude_ref,
        apply_best=apply_best, log=typer.echo,
    )
    typer.echo("\n" + (out_dir / "summary.md").read_text())
    typer.echo(f"Artifacts saved in {out_dir}")


@bench_app.command("apply-prompt")
def bench_apply_prompt(prompt_file: Path):
    """Copy a saved prompt file (e.g. best_prompt.txt) to prompts/score_system.txt."""
    if not prompt_file.exists():
        raise typer.BadParameter(f"File not found: {prompt_file}")
    target = PROMPTS_DIR / "score_system.txt"
    target.write_text(prompt_file.read_text())
    typer.echo(f"Updated {target} from {prompt_file}")


@bench_app.command("tailor")
def bench_tailor(file: Path = typer.Option(optimize.BENCH_DEFAULT),
                 models: Optional[str] = typer.Option(None, help="Comma-separated models or backend:model (default: `benchmark` in models.yaml)."),
                 jobs: int = typer.Option(3, help="Number of want=yes jobs to draft."),
                 judge: Optional[str] = typer.Option(None, help="Judge backend, or 'none' (default: the judge step)."),
                 judge_model: Optional[str] = typer.Option(None)):
    """Generate CVs and cover letters with several models and judge them blind."""
    mlist = [m.strip() for m in models.split(",") if m.strip()] if models else None
    out_dir = optimize.benchmark_tailor(
        file, models=mlist, n_jobs=jobs, judge=judge, judge_model=judge_model, log=typer.echo,
    )
    typer.echo("\n" + (out_dir / "judge_report.md").read_text())
    typer.echo(f"Blind drafts & report saved in {out_dir}")


if __name__ == "__main__":
    app()
