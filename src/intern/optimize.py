"""Survey ground-truth builder, 3x3 Gemini benchmark, and iterative prompt optimizer."""

from __future__ import annotations

import difflib
import html
import json
import random
import re
import sqlite3
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

import yaml
from pydantic import BaseModel, Field

from . import llm, models as model_settings
from .core import BENCH_DIR, PROMPTS_DIR, load_config, load_master_cv, load_profile, load_score_prompt
from .pipeline import adjust_score

BENCH_DEFAULT = BENCH_DIR / "dataset.json"

SYNTHETIC_JOBS = [
    {
        "id": -1, "source": "synthetic", "synthetic": True,
        "title": "Game Engine & Graphics Intern (Godot / Vulkan)",
        "company": "PixelForge Interactive", "location": "Remote (Worldwide)", "remote": True,
        "roles": ["gamedev", "graphics"], "regions": ["remote-global"], "tags": ["godot", "c++", "vulkan"],
        "url": "https://example.com/pixelforge-intern",
        "description": (
            "Join our small indie tools team for a paid 4-month remote internship (flexible UTC-8 to UTC+9). "
            "You will build shader utilities and editor plugins in Godot 4 and C++. Open to undergraduate and "
            "graduate students worldwide; no relocation or visa required. Stipend: $1,800/month."
        ),
    },
    {
        "id": -2, "source": "synthetic", "synthetic": True,
        "title": "Software Engineering Intern - Backend (Remote)",
        "company": "NorthStar Cloud", "location": "Remote", "remote": True,
        "roles": ["swe"], "regions": ["remote-global"], "tags": ["python", "fastapi", "docker"],
        "url": "https://example.com/northstar-intern",
        "description": (
            "Work with our Python and FastAPI backend team on distributed job pipelines for Summer 2027. "
            "Fully remote work culture with async collaboration.\n\n"
            "Requirements:\n- Pursuing a BS/MS in Computer Science.\n- Strong Python and Git fundamentals.\n"
            "- Legal compliance: Candidates must be physically located within the United States for the duration "
            "of the internship and authorized to work in the US without current or future visa sponsorship."
        ),
    },
    {
        "id": -3, "source": "synthetic", "synthetic": True,
        "title": "Research Scientist Intern - Geospatial AI",
        "company": "TerraVision Labs", "location": "Remote (Worldwide)", "remote": True,
        "roles": ["data_ml", "gis"], "regions": ["remote-global"], "tags": ["pytorch", "gis", "remote sensing"],
        "url": "https://example.com/terravision-intern",
        "description": (
            "Build foundation models for satellite imagery segmentation using PyTorch and QGIS workflows. "
            "Fully remote worldwide, competitive research stipend.\n\n"
            "Minimum Qualifications:\n- Currently enrolled in a PhD program in Computer Science, Geoinformatics, "
            "or a closely related field.\n- At least two first-author publications at CVPR, NeurIPS, or ICLR."
        ),
    },
    {
        "id": -4, "source": "synthetic", "synthetic": True,
        "title": "IoT & Embedded Systems Intern",
        "company": "QuickStart Ventures", "location": "Remote (Worldwide)", "remote": True,
        "roles": ["iot", "swe"], "regions": ["remote-global"], "tags": ["iot", "c++", "linux"],
        "url": "https://example.com/quickstart-iot",
        "description": (
            "Help build firmware prototypes for smart agriculture sensors using ESP32, C++, and Python. "
            "Commitment: 40 hours per week for 6 months (remote).\n\n"
            "Compensation: This is an unpaid educational internship for portfolio experience and academic credit only."
        ),
    },
    {
        "id": -5, "source": "synthetic", "synthetic": True,
        "title": "GIS & Spatial Software Engineering Intern",
        "company": "GeoPulse SEA", "location": "Singapore (Hybrid)", "remote": False,
        "roles": ["gis", "swe"], "regions": ["sea"], "tags": ["python", "qgis", "postgis"],
        "url": "https://example.com/geopulse-sg",
        "description": (
            "3-6 month paid internship in Singapore working on spatial data pipelines with Python, PostGIS, and QGIS. "
            "Open to undergraduate students from Southeast Asia; Training Employment Pass sponsorship is provided "
            "for eligible regional candidates. Start date flexible (May-August 2027)."
        ),
    },
    {
        "id": -6, "source": "synthetic", "synthetic": True,
        "title": "Cloud & AI Technical Intern (Business Development)",
        "company": "HyperScale Partners", "location": "Remote (APAC)", "remote": True,
        "roles": ["data_ml"], "regions": ["asia", "remote-asia"], "tags": ["ai", "cloud"],
        "url": "https://example.com/hyperscale-bd",
        "description": (
            "Support our APAC enterprise sales directors in cold-calling prospects, updating Salesforce CRM pipelines, "
            "and preparing quarterly sales slide decks for AI cloud accounts. No coding or engineering work involved."
        ),
    },
]


class PreLabelItem(BaseModel):
    job_id: int
    want: str = Field(description="One of: yes, maybe, no")
    eligible: bool
    why: str = Field(description="Short one-line reason")


class PreLabelBatch(BaseModel):
    items: list[PreLabelItem]


class PromptUpdate(BaseModel):
    diagnosis: str = Field(description="Root causes of the training errors observed")
    changes_made: list[str] = Field(description="Concrete bullet list of edits made to the system prompt")
    reasoning: str = Field(description="Why these general rules will reduce error without overfitting")
    new_system_prompt: str = Field(description="Complete updated system prompt text (under 350 words)")


class DraftGrade(BaseModel):
    label: str = Field(description="Draft label, e.g. 'Draft A'")
    factuality_ok: bool = Field(description="True only if ZERO unsupported facts were invented")
    invented_claims: list[str] = Field(description="Any claim not supported by profile or master CV")
    relevance_1_to_5: int
    tone_and_specificity_1_to_5: int
    rank: int = Field(description="1 = best, N = worst")
    critique: str = Field(description="Two concise sentences explaining strengths and flaws")


class TailorJudgment(BaseModel):
    grades: list[DraftGrade]
    winner: str = Field(description="Label of the best draft, e.g. 'Draft B'")
    summary: str


# ---------- Sampling & Survey ----------

def sample_bench_set(db: sqlite3.Connection, n_real: int = 20, out_path: Path = BENCH_DEFAULT,
                     seed: int = 42) -> list[dict]:
    rng = random.Random(seed)
    rows = db.execute(
        "SELECT * FROM jobs WHERE status != 'dropped' AND length(coalesce(description,'')) > 200"
    ).fetchall()

    # Stratify across regions first so non-US postings are well represented.
    buckets = {
        "remote-global": [], "remote-asia": [], "id": [], "sea": [],
        "asia": [], "remote-restricted": [], "us-eu": [],
    }
    for r in rows:
        regs = set(json.loads(r["regions"] or "[]"))
        for b in buckets:
            if b in regs:
                buckets[b].append(r)
                break
    for lst in buckets.values():
        rng.shuffle(lst)

    picked: list[sqlite3.Row] = []
    seen_ids: set[int] = set()
    # Pull round-robin from preferred buckets, capping US-only share.
    quotas = {"remote-global": 5, "remote-asia": 3, "id": 3, "sea": 4, "asia": 2, "remote-restricted": 2, "us-eu": 4}
    for b, q in quotas.items():
        for r in buckets[b][:q]:
            if r["id"] not in seen_ids and len(picked) < n_real:
                seen_ids.add(r["id"])
                picked.append(r)
    # Top up if any bucket had fewer items.
    rest = [r for r in rows if r["id"] not in seen_ids]
    rng.shuffle(rest)
    for r in rest:
        if len(picked) >= n_real:
            break
        picked.append(r)

    items = []
    for r in picked:
        items.append({
            "id": r["id"], "source": r["source"], "synthetic": False,
            "title": r["title"], "company": r["company"], "location": r["location"] or "",
            "remote": bool(r["remote"]), "url": r["url"],
            "tags": json.loads(r["tags"] or "[]"),
            "roles": json.loads(r["roles"] or "[]"),
            "regions": json.loads(r["regions"] or "[]"),
            "description": (r["description"] or "")[:6000],
            "truth": None,
        })
    for sj in SYNTHETIC_JOBS:
        items.append({**sj, "truth": None})

    # Deterministic 70/30 train/val split, stratified across real vs synthetic.
    rng.shuffle(items)
    syn = [x for x in items if x["synthetic"]]
    real = [x for x in items if not x["synthetic"]]
    for group in (real, syn):
        n_val = max(1, round(len(group) * 0.3))
        for i, item in enumerate(group):
            item["split"] = "val" if i < n_val else "train"

    # Preserve existing labels if file already exists.
    if out_path.exists():
        old = {x["id"]: x.get("truth") for x in json.loads(out_path.read_text())}
        for item in items:
            if item["id"] in old and old[item["id"]]:
                item["truth"] = old[item["id"]]

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(items, indent=2, ensure_ascii=False))
    return items


def load_bench_set(path: Path = BENCH_DEFAULT) -> list[dict]:
    if not path.exists():
        raise SystemExit(f"Benchmark set not found at {path}. Run `intern bench sample` first.")
    return json.loads(path.read_text())


def save_bench_set(items: list[dict], path: Path = BENCH_DEFAULT) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(items, indent=2, ensure_ascii=False))


def prelabel_with_claude(path: Path = BENCH_DEFAULT, model: str | None = None, log=print) -> int:
    """Use `claude -p` to fill draft ground-truth labels (marked source='claude') for human review."""
    items = load_bench_set(path)
    profile = load_profile()
    todo = [x for x in items if not x.get("truth")]
    if not todo:
        log("All jobs in the benchmark set already have labels.")
        return 0
    by_id = {x["id"]: x for x in items}
    labeled = 0
    for start in range(0, len(todo), 10):
        chunk = todo[start: start + 10]
        blocks = "\n\n---\n\n".join(llm._job_text(j, 3000) for j in chunk)
        prompt = f"""You are pre-labeling an internship benchmark set for this candidate.
For each Job ID {[j['id'] for j in chunk]}, decide:
- eligible: True if the candidate can realistically apply (location, work authorization, degree, dates), False otherwise.
- want: 'yes' (strong fit & eligible), 'maybe' (borderline), or 'no' (poor fit or ineligible).
- why: short 1-line explanation.

CANDIDATE PROFILE (YAML):
{yaml.safe_dump(profile, sort_keys=False, allow_unicode=True)}

POSTINGS:
{blocks}"""
        batch, meta = llm.ask(prompt, PreLabelBatch, role="score", model=model, backend="claude")
        for res in batch.items:
            w = res.want.strip().lower()
            if res.job_id in by_id and w in ("yes", "maybe", "no"):
                by_id[res.job_id]["truth"] = {
                    "want": w, "eligible": bool(res.eligible), "why": res.why.strip(), "source": "claude",
                }
                labeled += 1
        save_bench_set(items, path)
        log(f"  pre-labeled batch ({meta.duration_seconds:.1f}s, {meta.total_tokens} tok)")
    return labeled


# ---------- Error Function & Evaluation ----------

def pareto_front(candidates: list[dict], split: str = "train") -> list[dict]:
    """Non-dominated candidates on (yes_recall, no_reject, elig_acc, -mean_error)."""
    def vec(c: dict) -> tuple[float, float, float, float]:
        m = c[split]
        return (m["yes_recall"], m["no_reject"], m["elig_acc"], -m["mean_error"])

    front = []
    for a in candidates:
        va = vec(a)
        dominated = False
        for b in candidates:
            if b["iter"] == a["iter"]:
                continue
            vb = vec(b)
            if all(x >= y for x, y in zip(vb, va)) and any(x > y for x, y in zip(vb, va)):
                dominated = True
                break
        if not dominated:
            front.append(a)
    return front


def import_reviews(db: sqlite3.Connection, path: Path = BENCH_DEFAULT, seed: int = 42) -> int:
    """Import real `intern review` decisions (approved/applied vs skipped) as behavioral ground truth."""
    items = load_bench_set(path) if path.exists() else []
    by_id = {x["id"]: x for x in items}
    rows = db.execute(
        "SELECT * FROM jobs WHERE status IN ('approved','applied','interview','offer','rejected','skipped')"
    ).fetchall()
    rng = random.Random(seed + len(items))
    added = 0
    for r in rows:
        if r["id"] in by_id and (by_id[r["id"]].get("truth") or {}).get("source") == "human":
            continue  # never overwrite explicit survey labels
        applied_side = r["status"] in ("approved", "applied", "interview", "offer", "rejected")
        sjson = json.loads(r["score_json"]) if r["score_json"] else {}
        elig = True if applied_side else bool(sjson.get("eligible", True))
        truth = {
            "want": "yes" if applied_side else "no",
            "eligible": elig,
            "why": f"imported from real review decision (status={r['status']})",
            "source": "review",
        }
        if r["id"] in by_id:
            by_id[r["id"]]["truth"] = truth
        else:
            item = {
                "id": r["id"], "source": r["source"], "synthetic": False,
                "split": "val" if rng.random() < 0.3 else "train",
                "title": r["title"], "company": r["company"], "location": r["location"] or "",
                "remote": bool(r["remote"]), "url": r["url"],
                "tags": json.loads(r["tags"] or "[]"),
                "roles": json.loads(r["roles"] or "[]"),
                "regions": json.loads(r["regions"] or "[]"),
                "description": (r["description"] or "")[:6000],
                "truth": truth,
            }
            items.append(item)
            by_id[r["id"]] = item
        added += 1
    save_bench_set(items, path)
    return added

def job_error(truth: dict, pred: llm.Score | None, final_score: int | None) -> float:
    """Scalar error >= 0 (0.0 = perfect). Penalizes Yes false negatives 2x."""
    if pred is None or final_score is None:
        return 2.0
    want = truth["want"]
    elig = bool(truth["eligible"])
    lo, hi = {"yes": (70, 100), "maybe": (40, 69), "no": (0, 20 if not elig else 39)}[want]

    if lo <= final_score <= hi:
        dist = 0.0
    elif final_score < lo:
        dist = (lo - final_score) / 50.0
    else:
        dist = (final_score - hi) / 50.0

    weight = 1.0
    if want == "yes" and final_score < 70:
        weight = 2.0  # missing a good job hurts most
    elif want == "no" and final_score >= 65:
        weight = 1.5  # false positive wastes effort

    elig_pen = 0.5 if bool(pred.eligible) != elig else 0.0
    return round(dist * weight + elig_pen, 4)


def summarize_eval(records: list[dict], cutoff: int = 65) -> dict:
    n = len(records)
    if not n:
        return {"n": 0, "mean_error": 0.0, "yes_recall": 0.0, "no_reject": 0.0,
                "elig_acc": 0.0, "band_acc": 0.0, "valid_rate": 0.0}
    valid = [r for r in records if r["pred"] is not None]
    yes = [r for r in records if r["truth"]["want"] == "yes"]
    no = [r for r in records if r["truth"]["want"] == "no"]

    def in_band(r):
        if r["final_score"] is None:
            return False
        w, e = r["truth"]["want"], r["truth"]["eligible"]
        lo, hi = {"yes": (70, 100), "maybe": (40, 69), "no": (0, 20 if not e else 39)}[w]
        return lo <= r["final_score"] <= hi

    return {
        "n": n,
        "mean_error": round(sum(r["error"] for r in records) / n, 4),
        "yes_recall": round(sum(1 for r in yes if (r["final_score"] or 0) >= cutoff) / len(yes), 3) if yes else 1.0,
        "no_reject": round(sum(1 for r in no if (r["final_score"] if r["final_score"] is not None else 100) < cutoff) / len(no), 3) if no else 1.0,
        "elig_acc": round(sum(1 for r in valid if r["pred"]["eligible"] == r["truth"]["eligible"]) / n, 3),
        "band_acc": round(sum(1 for r in records if in_band(r)) / n, 3),
        "valid_rate": round(len(valid) / n, 3),
    }


def eval_jobs(jobs: list[dict], profile: dict, *, model: str, backend: str = "agy",
              system_prompt: str, batch_size: int = 8, bonus: int = 10) -> tuple[list[dict], dict]:
    """Run one model + prompt over labeled jobs; return (records, totals)."""
    records: list[dict] = []
    tot_dur = 0.0
    tot_in = tot_out = tot_think = tot_tok = 0

    for start in range(0, len(jobs), batch_size):
        chunk = jobs[start: start + batch_size]
        preds: dict[int, llm.Score] = {}
        try:
            if len(chunk) > 1:
                preds, meta = llm.score_batch(chunk, profile, model=model, backend=backend,
                                              system_prompt=system_prompt)
            else:
                s, meta = llm.score_with_meta(chunk[0], profile, model=model, backend=backend,
                                              system_prompt=system_prompt)
                preds = {chunk[0]["id"]: s}
            tot_dur += meta.duration_seconds
            tot_in += meta.input_tokens
            tot_out += meta.output_tokens
            tot_think += meta.thinking_tokens
            tot_tok += meta.total_tokens
        except Exception as e:
            # Fall back to single-job calls if a batch fails.
            for j in chunk:
                try:
                    s, meta = llm.score_with_meta(j, profile, model=model, backend=backend,
                                                  system_prompt=system_prompt)
                    preds[j["id"]] = s
                    tot_dur += meta.duration_seconds
                    tot_in += meta.input_tokens
                    tot_out += meta.output_tokens
                    tot_think += meta.thinking_tokens
                    tot_tok += meta.total_tokens
                except Exception as e2:
                    preds[j["id"]] = None  # type: ignore[assignment]
                    _ = (e, e2)

        for j in chunk:
            s = preds.get(j["id"])
            final = adjust_score(j, s, bonus) if s is not None else None
            err = job_error(j["truth"], s, final)
            records.append({
                "id": j["id"], "split": j.get("split", "train"),
                "title": j["title"], "company": j["company"], "location": j["location"],
                "truth": j["truth"],
                "pred": s.model_dump() if s is not None else None,
                "final_score": final, "error": err,
            })

    summary = summarize_eval(records)
    summary.update({
        "model": model, "backend": backend,
        "duration_seconds": round(tot_dur, 2),
        "input_tokens": tot_in, "output_tokens": tot_out,
        "thinking_tokens": tot_think, "total_tokens": tot_tok,
    })
    return records, summary


# ---------- Prompt Visual Snapshot (HTML + PNG screenshot) ----------

def save_prompt_snapshot(prompt_text: str, out_dir: Path, title: str, subtitle: str = "") -> Path:
    """Writes prompt.txt, prompt.html, and (if Playwright is installed) prompt.png."""
    (out_dir / "prompt.txt").write_text(prompt_text.rstrip() + "\n")
    html_doc = f"""<!doctype html><html><head><meta charset='utf-8'><title>{html.escape(title)}</title>
<style>
body {{ font-family: "Inter", "Segoe UI", system-ui, sans-serif; background: #0f172a; color: #e2e8f0;
       margin: 0; padding: 28px; width: 920px; }}
.card {{ background: #1e293b; border: 1px solid #334155; border-radius: 12px; padding: 22px 26px; }}
h1 {{ margin: 0 0 6px; font-size: 18px; color: #38bdf8; }}
.sub {{ margin: 0 0 16px; font-size: 13px; color: #94a3b8; }}
pre {{ white-space: pre-wrap; word-wrap: break-word; font-family: "JetBrains Mono", monospace;
       font-size: 13px; line-height: 1.5; background: #0f172a; border-radius: 8px;
       padding: 16px; margin: 0; color: #f1f5f9; border: 1px solid #334155; }}
</style></head><body><div class='card'>
<h1>{html.escape(title)}</h1>
<div class='sub'>{html.escape(subtitle)}</div>
<pre>{html.escape(prompt_text)}</pre>
</div></body></html>"""
    html_path = out_dir / "prompt.html"
    html_path.write_text(html_doc)

    png_path = out_dir / "prompt.png"
    try:
        from playwright.sync_api import sync_playwright
        with sync_playwright() as p:
            browser = p.chromium.launch()
            page = browser.new_page(viewport={"width": 980, "height": 600})
            page.goto(html_path.resolve().as_uri())
            page.screenshot(path=str(png_path), full_page=True)
            browser.close()
        return png_path
    except Exception:
        return html_path


# ---------- 3x3 Gemini Scoring Benchmark ----------

def benchmark_score_models(path: Path = BENCH_DEFAULT, models: list[str] | None = None,
                           batch_size: int = 8, include_claude: bool = False,
                           prompt_path: Path | None = None, workers: int = 3, log=print) -> Path:
    items = [x for x in load_bench_set(path) if x.get("truth")]
    if not items:
        raise SystemExit("No labeled jobs found. Run `intern bench survey` first.")
    profile = load_profile()
    cfg = load_config()
    bonus = cfg.get("remote_foreign_bonus", 0)
    sys_prompt = load_score_prompt(prompt_path)

    specs = models or model_settings.load()["benchmark"]["score"]
    targets = [model_settings.parse_spec(m, "score") for m in specs]
    if include_claude and ("claude", "") not in targets:
        targets.append(("claude", ""))

    run_dir = BENCH_DIR / "score_runs" / datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir.mkdir(parents=True, exist_ok=True)
    save_prompt_snapshot(sys_prompt, run_dir, "Benchmark system prompt", f"{len(items)} labeled jobs")

    def _run_one(backend: str, model: str) -> dict:
        recs, summary = eval_jobs(items, profile, model=model, backend=backend,
                                  system_prompt=sys_prompt, batch_size=batch_size, bonus=bonus)
        return {"summary": summary, "records": recs}

    all_results = []
    max_w = max(1, min(workers, len(targets)))
    log(f"Running {len(targets)} model(s) on {len(items)} jobs (workers={max_w})...")
    with ThreadPoolExecutor(max_workers=max_w) as pool:
        futs = {pool.submit(_run_one, b, m): (b, m or "claude-default") for b, m in targets}
        for fut in as_completed(futs):
            b, label = futs[fut]
            try:
                res = fut.result()
            except (Exception, SystemExit) as e:  # one retired model must not stop the others
                log(f"  FAILED {b}:{label}: {str(e).splitlines()[0][:200]}")
                continue
            if not res["summary"]["total_tokens"] and all(r["pred"] is None for r in res["records"]):
                log(f"  FAILED {b}:{label}: no valid answer")
                continue
            s = res["summary"]
            all_results.append(res)
            log(f"  done {b}:{label:<26} err={s['mean_error']:.3f}  yes_rec={s['yes_recall']:.0%}  "
                f"no_rej={s['no_reject']:.0%}  elig={s['elig_acc']:.0%}  "
                f"time={s['duration_seconds']:.1f}s  tok={s['total_tokens']}")
            (run_dir / "results.json").write_text(json.dumps(all_results, indent=2, ensure_ascii=False))

    if not all_results:
        raise SystemExit("No model gave a valid result. Check `intern models list`.")
    all_results.sort(key=lambda x: x["summary"]["mean_error"])
    (run_dir / "results.json").write_text(json.dumps(all_results, indent=2, ensure_ascii=False))

    lines = [
        f"# Scoring Benchmark ({len(items)} labeled jobs)", "",
        "| model | backend | error ↓ | Yes recall | No reject | elig acc | band acc | valid | time (s) | tokens |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for res in all_results:
        s = res["summary"]
        lines.append(
            f"| `{s['model']}` | {s['backend']} | {s['mean_error']:.3f} | {s['yes_recall']:.0%} | "
            f"{s['no_reject']:.0%} | {s['elig_acc']:.0%} | {s['band_acc']:.0%} | {s['valid_rate']:.0%} | "
            f"{s['duration_seconds']:.1f} | {s['total_tokens']} |"
        )
    best_recs = [r for r in all_results[0]["records"] if r["error"] > 0]
    if best_recs:
        lines += ["", f"## Disagreements for top model (`{all_results[0]['summary']['model']}`)", ""]
        for r in sorted(best_recs, key=lambda x: -x["error"]):
            p = r["pred"] or {}
            lines.append(
                f"- **#{r['id']} {r['title']} @ {r['company']}** (err {r['error']:.2f}): "
                f"truth=`{r['truth']['want']}` elig=`{r['truth']['eligible']}` ({r['truth'].get('why','')}) | "
                f"pred=`{r['final_score']}` elig=`{p.get('eligible')}` — {p.get('eligibility_notes','')} {p.get('summary','')}"
            )
    report = "\n".join(lines) + "\n"
    (run_dir / "report.md").write_text(report)
    return run_dir


# ---------- Iterative Prompt Optimizer (GEPA-style Pareto + Minibatch Reflection) ----------

MINIBATCH_FAILURES = 5


def _propose_mutation(parent: dict, profile: dict, jobs_by_id: dict[int, dict],
                      history: list[dict], *, optimizer_backend: str,
                      optimizer_model: str | None) -> tuple[PromptUpdate, llm.CallMeta]:
    errors = sorted([r for r in parent["train_records"] if r["error"] > 0], key=lambda x: -x["error"])[:MINIBATCH_FAILURES]
    err_lines = []
    for r in errors:
        p = r["pred"] or {}
        desc = (jobs_by_id.get(r["id"], {}).get("description") or "")[:1200]
        err_lines.append(
            f"- Job #{r['id']}: {r['title']} @ {r['company']} ({r['location']})\n"
            f"  USER GROUND TRUTH: want={r['truth']['want']}, eligible={r['truth']['eligible']}, why={r['truth'].get('why', '(none)')}\n"
            f"  MODEL PREDICTION: final_score={r['final_score']}, eligible={p.get('eligible')}, "
            f"remote_open={p.get('remote_open_to_candidate')}, error={r['error']}\n"
            f"  MODEL REASONING: {p.get('eligibility_notes', '')} | {p.get('summary', '')}\n"
            f"  DESCRIPTION EXCERPT: {desc}"
        )
    hist_lines = [
        f"iter_{h['iter']:02d} ({h['op']} from {h['parent']}): train_err={h['train']['mean_error']:.3f}, "
        f"val_err={h['val']['mean_error']:.3f}, yes_rec={h['train']['yes_recall']:.0%}, "
        f"no_rej={h['train']['no_reject']:.0%}, elig={h['train']['elig_acc']:.0%}"
        for h in history
    ]
    prompt = f"""You are a prompt-optimization engineer using reflective trace analysis (GEPA/TextGrad).

GOAL: Minimize screening error against the user's labeled preferences on UNSEEN postings.
Error definition:
- Target bands: want=yes -> 70..100, want=maybe -> 40..69, want=no -> 0..39 (<=20 if ineligible).
- False negatives on want=yes are penalized 2x. False positives on want=no (>=65) are penalized 1.5x.
- Wrong `eligible` boolean adds +0.5 penalty.

HARD RULES FOR YOUR NEW SYSTEM PROMPT:
1. Generalize principles — NEVER mention specific company names, job IDs, or exact titles from the errors.
2. Keep the prompt concise (under 350 words), crisp, and dense with rules rather than long examples.
3. Preserve the JSON output requirement and 0-100 scoring / eligibility contract.
4. Fix the concrete failure patterns shown in this focused minibatch without breaking other objectives.

CANDIDATE PROFILE (YAML):
{yaml.safe_dump(profile, sort_keys=False, allow_unicode=True)}

PARENT SYSTEM PROMPT (iter_{parent['iter']:02d}):
```
{parent['prompt']}
```

ARCHIVE HISTORY:
{chr(10).join(hist_lines)}

FOCUSED MINIBATCH OF WORST TRAINING ERRORS ({len(errors)} shown):
{chr(10).join(err_lines) or '(no errors)'}"""
    return llm.ask(prompt, PromptUpdate, role="optimize", model=optimizer_model,
                   backend=optimizer_backend, temperature=0.3)


def _propose_merge(parent_a: dict, parent_b: dict, profile: dict, *,
                   optimizer_backend: str, optimizer_model: str | None) -> tuple[PromptUpdate, llm.CallMeta]:
    ta, tb = parent_a["train"], parent_b["train"]
    prompt = f"""You are a prompt-optimization engineer performing a GEPA Pareto merge.
Combine the complementary strengths of two Pareto-optimal system prompts into ONE concise prompt (under 350 words).
Never hardcode company names or job titles. Preserve the JSON output and 0-100 scoring / eligibility contract.

CANDIDATE PROFILE (YAML):
{yaml.safe_dump(profile, sort_keys=False, allow_unicode=True)}

PROMPT A (iter_{parent_a['iter']:02d} — err={ta['mean_error']:.3f}, yes_rec={ta['yes_recall']:.0%}, no_rej={ta['no_reject']:.0%}, elig={ta['elig_acc']:.0%}):
```
{parent_a['prompt']}
```

PROMPT B (iter_{parent_b['iter']:02d} — err={tb['mean_error']:.3f}, yes_rec={tb['yes_recall']:.0%}, no_rej={tb['no_reject']:.0%}, elig={tb['elig_acc']:.0%}):
```
{parent_b['prompt']}
```"""
    return llm.ask(prompt, PromptUpdate, role="optimize", model=optimizer_model,
                   backend=optimizer_backend, temperature=0.2)


def _select_next_parents(archive: list[dict], merged_pairs: set[tuple[int, int]],
                         mutated_counts: dict[int, int]) -> tuple[str, dict, dict | None]:
    """GEPA selection: merge complementary Pareto parents when available, else mutate least-explored Pareto parent."""
    front = pareto_front(archive, split="train")
    if len(front) >= 2:
        # Pair the strongest Yes-recall parent with the strongest eligibility/rejection parent.
        best_rec = max(front, key=lambda c: (c["train"]["yes_recall"], -c["train"]["mean_error"]))
        best_elig = max(front, key=lambda c: (c["train"]["elig_acc"], c["train"]["no_reject"], -c["train"]["mean_error"]))
        pair = tuple(sorted((best_rec["iter"], best_elig["iter"])))
        if best_rec["iter"] != best_elig["iter"] and pair not in merged_pairs:
            return "merge", best_rec, best_elig
    # Otherwise pick from the Pareto front: prefer fewer mutations first, then lowest train error.
    parent = min(front, key=lambda c: (mutated_counts.get(c["iter"], 0), c["train"]["mean_error"]))
    return "mutate", parent, None


def optimize_prompt(path: Path = BENCH_DEFAULT, *, model: str | None = None,
                    optimizer: str | None = None, optimizer_model: str | None = None,
                    iters: int = 4, batch_size: int = 8, claude_ref: bool = True,
                    apply_best: bool = False, log=print) -> Path:
    items = [x for x in load_bench_set(path) if x.get("truth")]
    if len(items) < 4:
        raise SystemExit("Label at least 4 jobs first (`intern bench survey`).")
    train_jobs = [x for x in items if x.get("split", "train") == "train"]
    val_jobs = [x for x in items if x.get("split") == "val"]
    if not train_jobs:
        train_jobs, val_jobs = items, []
    jobs_by_id = {x["id"]: x for x in items}

    target_backend, model = model_settings.parse_spec(model, "score") if model else model_settings.resolve("score")
    optimizer, optimizer_model = model_settings.resolve("optimize", optimizer, optimizer_model)
    profile = load_profile()
    bonus = load_config().get("remote_foreign_bonus", 0)
    current_prompt = load_score_prompt()

    run_dir = BENCH_DIR / "opt_runs" / f"{datetime.now().strftime('%Y%m%d-%H%M%S')}-{re.sub(r'[^A-Za-z0-9._-]+', '-', model or target_backend)}"
    run_dir.mkdir(parents=True, exist_ok=True)

    claude_baseline = None
    if claude_ref and optimizer == "claude":
        try:
            log("  baseline check with claude -p...")
            _, claude_baseline = eval_jobs(items, profile, model=optimizer_model or "", backend="claude",
                                           system_prompt=current_prompt, batch_size=batch_size, bonus=bonus)
            log(f"    claude ref: err={claude_baseline['mean_error']:.3f}  "
                f"yes_rec={claude_baseline['yes_recall']:.0%}  elig={claude_baseline['elig_acc']:.0%}")
        except Exception as e:
            log(f"    claude ref skipped: {e}")

    archive: list[dict] = []
    best: dict | None = None
    merged_pairs: set[tuple[int, int]] = set()
    mutated_counts: dict[int, int] = {}
    pending_op = "seed"
    pending_parent_label = "-"
    pending_parent_prompt: str | None = None
    pending_update_record: dict | None = None
    no_improve_streak = 0

    for i in range(iters + 1):
        it_dir = run_dir / f"iter_{i:02d}"
        it_dir.mkdir(parents=True, exist_ok=True)
        log(f"\n[iter {i:02d}] ({pending_op} from {pending_parent_label}) evaluating {model} "
            f"on {len(train_jobs)} train + {len(val_jobs)} val...")

        train_recs, train_sum = eval_jobs(train_jobs, profile, model=model, backend=target_backend,
                                          system_prompt=current_prompt, batch_size=batch_size, bonus=bonus)
        val_recs, val_sum = (
            eval_jobs(val_jobs, profile, model=model, backend=target_backend,
                      system_prompt=current_prompt, batch_size=batch_size, bonus=bonus)
            if val_jobs else ([], summarize_eval([]))
        )

        metric_line = (
            f"train err={train_sum['mean_error']:.3f} (yes_rec={train_sum['yes_recall']:.0%}, no_rej={train_sum['no_reject']:.0%}, elig={train_sum['elig_acc']:.0%}) | "
            f"val err={val_sum['mean_error']:.3f} (yes_rec={val_sum['yes_recall']:.0%}, elig={val_sum['elig_acc']:.0%})"
        )
        log(f"  {metric_line}")

        snap = save_prompt_snapshot(current_prompt, it_dir, f"Iteration {i:02d} ({pending_op}) — {model}", metric_line)
        diff_text = ""
        if pending_parent_prompt is not None:
            diff_text = "".join(difflib.unified_diff(
                pending_parent_prompt.splitlines(keepends=True), current_prompt.splitlines(keepends=True),
                fromfile=f"{pending_parent_label}/prompt.txt", tofile=f"iter_{i:02d}/prompt.txt",
            ))
            (it_dir / "prompt.diff").write_text(diff_text or "(no changes)\n")
        if pending_update_record:
            u = pending_update_record
            (it_dir / "optimizer_reasoning.md").write_text(
                f"# Optimizer Reasoning (created iter_{i:02d} via {pending_op} from {pending_parent_label})\n\n"
                f"Optimizer: `{u['opt_backend']}:{u['opt_model']}` ({u['duration_seconds']:.1f}s, {u['total_tokens']} tok)\n\n"
                f"## Diagnosis\n\n{u['diagnosis']}\n\n"
                f"## Changes Made\n\n" + "\n".join(f"- {c}" for c in u["changes_made"]) + "\n\n"
                f"## Reasoning\n\n{u['reasoning']}\n"
            )

        (it_dir / "results.json").write_text(json.dumps({
            "iter": i, "op": pending_op, "parent": pending_parent_label,
            "train_summary": train_sum, "val_summary": val_sum,
            "train_records": train_recs, "val_records": val_recs,
        }, indent=2, ensure_ascii=False))

        key_err = val_sum["mean_error"] if val_jobs else train_sum["mean_error"]
        entry = {
            "iter": i, "op": pending_op, "parent": pending_parent_label,
            "train": train_sum, "val": val_sum, "key_err": key_err,
            "train_records": train_recs,
            "prompt": current_prompt, "snapshot": snap.name, "diff": diff_text,
            "update": pending_update_record,
        }
        archive.append(entry)

        if best is None or (key_err, train_sum["mean_error"]) < (best["key_err"], best["train"]["mean_error"]):
            best = entry
            no_improve_streak = 0
        else:
            no_improve_streak += 1

        front_ids = [c["iter"] for c in pareto_front(archive, split="train")]
        log(f"  pareto front (train): {[f'iter_{k:02d}' for k in front_ids]}")

        if i == iters or train_sum["mean_error"] == 0.0 or no_improve_streak >= 3:
            reason = "reached max iterations" if i == iters else ("train error = 0" if train_sum["mean_error"] == 0.0 else "no val improvement 3x")
            log(f"  stopping: {reason}.")
            break

        op, pa, pb = _select_next_parents(archive, merged_pairs, mutated_counts)
        if op == "merge" and pb is not None:
            log(f"  proposing Pareto merge of iter_{pa['iter']:02d} + iter_{pb['iter']:02d} via {optimizer}...")
            merged_pairs.add(tuple(sorted((pa["iter"], pb["iter"]))))
            update, opt_meta = _propose_merge(pa, pb, profile, optimizer_backend=optimizer, optimizer_model=optimizer_model)
            pending_parent_label = f"iter_{pa['iter']:02d}+iter_{pb['iter']:02d}"
        else:
            log(f"  mutating Pareto parent iter_{pa['iter']:02d} on top {MINIBATCH_FAILURES} train errors via {optimizer}...")
            mutated_counts[pa["iter"]] = mutated_counts.get(pa["iter"], 0) + 1
            update, opt_meta = _propose_mutation(pa, profile, jobs_by_id, archive,
                                                 optimizer_backend=optimizer, optimizer_model=optimizer_model)
            pending_parent_label = f"iter_{pa['iter']:02d}"

        pending_op = op
        pending_parent_prompt = pa["prompt"]
        pending_update_record = {
            **update.model_dump(), "opt_backend": opt_meta.backend, "opt_model": opt_meta.model,
            "duration_seconds": round(opt_meta.duration_seconds, 2), "total_tokens": opt_meta.total_tokens,
        }
        current_prompt = update.new_system_prompt.strip()

    assert best is not None
    best_path = run_dir / "best_prompt.txt"
    best_path.write_text(best["prompt"].rstrip() + "\n")
    final_front = {c["iter"] for c in pareto_front(archive, split="train")}

    lines = [
        f"# Prompt Optimization Log (`{model}` — GEPA Pareto + Minibatch Reflection)", "",
        f"- Target model: `{target_backend}:{model}`",
        f"- Optimizer: `{optimizer}`",
        f"- Dataset: {len(train_jobs)} train / {len(val_jobs)} holdout val",
        f"- **Best holdout iteration: `iter_{best['iter']:02d}`** (val err `{best['val']['mean_error']:.3f}`, train err `{best['train']['mean_error']:.3f}`)",
        "- Legend: `★` best holdout val, `◆` on train Pareto front",
        "",
    ]
    if claude_baseline:
        lines.append(
            f"- Claude reference baseline (all {len(items)} jobs): err `{claude_baseline['mean_error']:.3f}`, "
            f"Yes recall `{claude_baseline['yes_recall']:.0%}`, elig acc `{claude_baseline['elig_acc']:.0%}`\n"
        )
    lines += [
        "| iter | op | parent | train err ↓ | val err ↓ | val Yes rec | val No rej | val elig | time (s) | tokens | snapshot |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for h in archive:
        t, v = h["train"], h["val"]
        badges = (" ★" if h["iter"] == best["iter"] else "") + (" ◆" if h["iter"] in final_front else "")
        lines.append(
            f"| `iter_{h['iter']:02d}`{badges} | {h['op']} | `{h['parent']}` | {t['mean_error']:.3f} | "
            f"{v['mean_error']:.3f} | {v['yes_recall']:.0%} | {v['no_reject']:.0%} | {v['elig_acc']:.0%} | "
            f"{t['duration_seconds'] + v['duration_seconds']:.1f} | {t['total_tokens'] + v['total_tokens']} | "
            f"[iter_{h['iter']:02d}/{h['snapshot']}](iter_{h['iter']:02d}/{h['snapshot']}) |"
        )
    for h in archive:
        lines += ["", f"## Iteration {h['iter']:02d} (`{h['op']}` from `{h['parent']}`)", ""]
        if h["update"]:
            u = h["update"]
            lines += [
                "### Optimizer diagnosis & changes", "",
                u["diagnosis"], "",
                *[f"- {c}" for c in u["changes_made"]], "",
                f"**Reasoning:** {u['reasoning']}", "",
            ]
        if h["diff"]:
            lines += ["### Diff from parent", "", "```diff", h["diff"].rstrip(), "```", ""]
    (run_dir / "summary.md").write_text("\n".join(lines) + "\n")

    if apply_best:
        (PROMPTS_DIR / "score_system.txt").write_text(best["prompt"].rstrip() + "\n")
        log(f"Applied best prompt (iter_{best['iter']:02d}) to prompts/score_system.txt.")
    return run_dir


# ---------- Blind Tailoring Benchmark (with optional Claude judge) ----------

def benchmark_tailor(path: Path = BENCH_DEFAULT, *, models: list[str] | None = None,
                     n_jobs: int = 3, judge: str | None = None, judge_model: str | None = None,
                     seed: int = 42, log=print) -> Path:
    items = [x for x in load_bench_set(path) if (x.get("truth") or {}).get("want") == "yes"]
    if not items:
        raise SystemExit("No jobs labeled want='yes' in benchmark set. Run `intern bench survey` first.")
    chosen = items[:n_jobs]
    profile = load_profile()
    master = load_master_cv()
    model_list = models or model_settings.load()["benchmark"]["tailor"]
    targets = {m: model_settings.parse_spec(m, "tailor") for m in model_list}
    if judge != "none":
        judge, judge_model = model_settings.resolve("judge", judge, judge_model)

    run_dir = BENCH_DIR / "tailor_runs" / datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)

    scores_by_model: dict[str, list[dict]] = {m: [] for m in model_list}
    report_lines = [f"# Tailoring Benchmark ({len(chosen)} jobs × {len(model_list)} models)", ""]

    for job in chosen:
        jdir = run_dir / f"job_{job['id']}"
        jdir.mkdir(parents=True, exist_ok=True)
        log(f"\n  Job #{job['id']}: {job['title']} @ {job['company']}")
        drafts = []
        log(f"    drafting with {len(model_list)} models in parallel...")
        with ThreadPoolExecutor(max_workers=len(model_list)) as pool:
            futs = {pool.submit(llm.tailor_with_meta, job, profile, master, model=targets[m][1], backend=targets[m][0]): m
                    for m in model_list}
            for fut in as_completed(futs):
                m = futs[fut]
                try:
                    d, meta = fut.result()
                    drafts.append({"model": m, "draft": d.model_dump(), "meta": meta.__dict__})
                    log(f"      done {m:<26} ({meta.duration_seconds:.1f}s, {meta.total_tokens} tok)")
                except (Exception, SystemExit) as e:
                    log(f"      FAILED {m}: {e.__class__.__name__}: {str(e)[:160]}")
        if not drafts:
            continue

        rng.shuffle(drafts)
        labels = [f"Draft {chr(65 + idx)}" for idx in range(len(drafts))]
        mapping = {lbl: d["model"] for lbl, d in zip(labels, drafts)}
        (jdir / "mapping.json").write_text(json.dumps(mapping, indent=2))
        for lbl, d in zip(labels, drafts):
            slug = lbl.lower().replace(" ", "_")
            (jdir / f"{slug}_cv.md").write_text(d["draft"]["cv_markdown"])
            (jdir / f"{slug}_cover_letter.md").write_text(d["draft"]["cover_letter_markdown"])

        if judge != "none":
            log(f"    judging blind with {judge}...")
            blocks = []
            for lbl, d in zip(labels, drafts):
                blocks.append(
                    f"=== {lbl} ===\n[CV]\n{d['draft']['cv_markdown']}\n\n"
                    f"[COVER LETTER]\n{d['draft']['cover_letter_markdown']}"
                )
            jprompt = f"""You are a strict hiring manager and fact-checker judging anonymized application drafts.
Grade EVERY draft ({', '.join(labels)}) against the CANDIDATE PROFILE, MASTER CV, and POSTING.
Any invented employer, date, metric, tool, or skill MUST set factuality_ok=false and list the invented claim.
Rank from 1 (best) to {len(labels)} (worst).

CANDIDATE PROFILE:
{yaml.safe_dump(profile, sort_keys=False, allow_unicode=True)}

MASTER CV:
{master}

POSTING:
{llm._job_text(job, 4000)}

DRAFTS:
{chr(10).join(blocks)}"""
            judgment, jmeta = llm.ask(jprompt, TailorJudgment, role="judge",
                                      model=judge_model, backend=judge)
            (jdir / "judgment.json").write_text(judgment.model_dump_json(indent=2))
            report_lines += [f"## Job #{job['id']}: {job['title']} @ {job['company']}", "",
                             f"Winner: **{mapping.get(judgment.winner, judgment.winner)}** ({judgment.winner}) — {judgment.summary}", ""]
            for g in sorted(judgment.grades, key=lambda x: x.rank):
                mdl = mapping.get(g.label, g.label)
                scores_by_model.setdefault(mdl, []).append(g.model_dump())
                report_lines.append(
                    f"- #{g.rank} `{mdl}` ({g.label}): fact_ok={g.factuality_ok}, rel={g.relevance_1_to_5}/5, "
                    f"tone={g.tone_and_specificity_1_to_5}/5 — {g.critique}"
                    + (f" **INVENTED: {g.invented_claims}**" if g.invented_claims else "")
                )
            report_lines.append("")

    if judge != "none":
        report_lines += [
            "## Overall Leaderboard", "",
            "| model | avg rank ↓ | factuality | avg relevance | avg tone |",
            "|---|---:|---:|---:|---:|",
        ]
        rows = []
        for m, gs in scores_by_model.items():
            if not gs:
                continue
            rows.append((
                sum(g["rank"] for g in gs) / len(gs), m,
                sum(1 for g in gs if g["factuality_ok"]) / len(gs),
                sum(g["relevance_1_to_5"] for g in gs) / len(gs),
                sum(g["tone_and_specificity_1_to_5"] for g in gs) / len(gs),
            ))
        for avg_rank, m, fact, rel, tone in sorted(rows):
            report_lines.append(f"| `{m}` | {avg_rank:.2f} | {fact:.0%} | {rel:.1f}/5 | {tone:.1f}/5 |")

    (run_dir / "judge_report.md").write_text("\n".join(report_lines) + "\n")
    return run_dir
