"""Local, zero-LLM ATS sanity check for tailored CVs.

Checks three real things that hurt applications without encouraging keyword stuffing:
1. Real skills in profile.yaml that appear in the posting but were dropped from the tailored CV.
2. Semantic skills from score_json['matched_skills'] missing from the tailored CV.
3. PDF text extractability and 1-page length (via pdftotext / pdfinfo when available).
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

_STOP = {"search", "and", "or", "with", "for", "the", "tools", "basic", "systems"}
_UPPER_ONLY = {"AI", "ML", "VR", "AR", "XR", "UI", "OS", "DB", "CI", "CD", "S3", "QA", "RL", "PM", "ID", "EU", "US"}


def _expand_token(raw: str) -> list[str]:
    """Turn a compound profile entry like 'AWS EC2/S3' or 'OpenGL 4.6 (DSA)' into clean tokens."""
    out: list[str] = []
    # Split out parenthetical sub-items, e.g. 'ESP32 (Arduino/PlatformIO)'
    m = re.match(r"^([^()]+?)\s*\(([^()]+)\)\s*$", raw.strip())
    chunks = [m.group(1), m.group(2)] if m else [raw.strip()]
    for chunk in chunks:
        # Handle 'AWS EC2/S3' -> keep 'AWS' plus 'EC2', 'S3'
        for part in re.split(r"\s*[,;/|&]\s*", chunk):
            part = part.strip()
            if not part:
                continue
            out.append(part)
            # Add base versionless name: 'OpenGL 4.6' -> 'OpenGL', 'C++17' -> 'C++'
            base = re.sub(r"\s+\d+(?:\.\d+)*$", "", part)
            if base != part and len(base) >= 2:
                out.append(base)
            if re.match(r"^C\+\+\d+$", part, re.I):
                out.append("C++")
            # Leading cloud/platform prefix like 'AWS EC2' -> 'AWS' and 'EC2'
            if part.startswith("AWS ") and len(part.split()) == 2:
                out.extend(part.split())
    return [t for t in out if t and t.lower() not in _STOP]


def extract_profile_skills(profile: dict) -> list[str]:
    """Return deduplicated list of real candidate skills from profile.yaml."""
    raw: list[str] = []
    for val in (profile.get("skills") or {}).values():
        if isinstance(val, list):
            raw.extend(str(x) for x in val)
    for proj in profile.get("projects") or []:
        raw.extend(str(x) for x in (proj.get("tech") or []))

    seen: set[str] = set()
    skills: list[str] = []
    for item in raw:
        for tok in _expand_token(item):
            key = tok.lower()
            if key not in seen:
                seen.add(key)
                skills.append(tok)
    return skills


def has_skill(text: str, skill: str) -> bool:
    """Boundary-aware skill matcher that avoids English false positives ('go', 'c')."""
    if not text or not skill:
        return False
    s = skill.strip()
    low = s.lower()
    if low == "go":
        return bool(
            re.search(r"(?<![a-z0-9])golang(?![a-z0-9])", text, re.I)
            or re.search(r"(?:^|[\s,(/|])Go(?=\s*(?:,|/|programming|language|backend|services|unit|\)))", text)
            or re.search(r"(?:,|/|\bin\s+)Go(?![A-Za-z0-9])", text)
        )
    if low == "c":
        return bool(
            re.search(r"(?:^|[\s,(/|])C(?=/C\+\+|,|99\b|11\b|17\b|23\b|\s+programming)", text)
            or re.search(r"(?:,|\bin)\s+C(?![A-Za-z0-9+#])", text)
        )
    flags = 0 if s in _UPPER_ONLY else re.I
    pat = rf"(?<![A-Za-z0-9+#]){re.escape(s)}(?![A-Za-z0-9+#])"
    return bool(re.search(pat, text, flags))


def check_pdf(cv_path: Path, profile: dict) -> dict:
    """Check PDF page count and plain-text extractability using pdfinfo/pdftotext."""
    if cv_path.suffix.lower() != ".pdf" or not cv_path.exists():
        return {"checked": False, "note": f"Not a PDF ({cv_path.name}); install Playwright for PDF export."}
    res: dict = {"checked": True, "pages": None, "extractable": None, "warnings": []}

    if shutil.which("pdfinfo"):
        p = subprocess.run(["pdfinfo", str(cv_path)], capture_output=True, text=True, timeout=10)
        m = re.search(r"^Pages:\s+(\d+)", p.stdout, re.M)
        if m:
            res["pages"] = int(m.group(1))
            if res["pages"] > 1:
                res["warnings"].append(f"CV is {res['pages']} pages (target: 1 page).")

    if shutil.which("pdftotext"):
        p = subprocess.run(["pdftotext", str(cv_path), "-"], capture_output=True, text=True, timeout=10)
        extracted = p.stdout.strip()
        res["extractable"] = len(extracted) > 100
        if not res["extractable"]:
            res["warnings"].append("PDF text extraction returned very little text (possible image/font issue).")
        else:
            email = (profile.get("email") or "").strip()
            if email and email.lower() not in extracted.lower():
                res["warnings"].append(f"Email `{email}` was not found in extracted PDF text.")
            name = (profile.get("name") or "").strip()
            if name and name.lower() not in extracted.lower():
                res["warnings"].append(f"Name `{name}` was not found in extracted PDF text.")
    return res


def ats_check(job, profile: dict, cv_markdown: str, cv_path: Path) -> dict:
    desc = f"{job['title'] or ''}\n{job['description'] or ''}"
    profile_skills = extract_profile_skills(profile)
    in_posting = [s for s in profile_skills if has_skill(desc, s)]
    matched = [s for s in in_posting if has_skill(cv_markdown, s)]
    dropped = [s for s in in_posting if s not in matched]

    score_data = json.loads(job["score_json"]) if job["score_json"] else {}
    score_missing = [
        s for s in (score_data.get("matched_skills") or [])
        if isinstance(s, str) and s.strip() and not has_skill(cv_markdown, s.strip())
    ]
    gaps = [g for g in (score_data.get("gaps") or []) if isinstance(g, str) and g.strip()]
    pdf = check_pdf(cv_path, profile)

    return {
        "matched_skills": matched,
        "dropped_skills": dropped,
        "score_matched_missing": score_missing,
        "true_gaps": gaps,
        "pdf": pdf,
    }


def format_ats_report(res: dict) -> str:
    lines = ["# ATS & CV Sanity Check", ""]
    pdf = res["pdf"]
    if pdf.get("checked"):
        pages = pdf.get("pages")
        page_str = f"{pages} page(s)" if pages is not None else "unknown pages"
        ext_str = "clean" if pdf.get("extractable") else "FAILED"
        lines.append(f"- **PDF:** {page_str}, text extraction: {ext_str}")
        for w in pdf.get("warnings") or []:
            lines.append(f"- **WARNING:** {w}")
    else:
        lines.append(f"- **PDF:** {pdf.get('note')}")

    lines += [
        "",
        f"## Matched real skills ({len(res['matched_skills'])})",
        ", ".join(res["matched_skills"]) if res["matched_skills"] else "*(none detected verbatim)*",
        "",
        f"## Dropped real skills — you have these, consider adding ({len(res['dropped_skills'])})",
        ", ".join(res["dropped_skills"]) if res["dropped_skills"] else "None — every overlapping profile skill is present.",
    ]
    if res["score_matched_missing"]:
        lines += [
            "",
            "## Additional matched skills from scoring not verbatim in CV",
            ", ".join(res["score_matched_missing"]),
        ]
    if res["true_gaps"]:
        lines += [
            "",
            "## True gaps from posting (do NOT invent)",
            ", ".join(res["true_gaps"]),
        ]
    return "\n".join(lines) + "\n"
