"""Markdown -> HTML -> PDF. PDF needs the optional Playwright extra."""

from __future__ import annotations

import html
import re
from pathlib import Path

import markdown

CSS = """
@page { size: A4; margin: 10mm 13mm; }
body { font-family: "Inter", "Helvetica Neue", Arial, sans-serif; font-size: 10.5pt;
       line-height: 1.28; color: #111; max-width: 780px; margin: auto; }
h1 { font-size: 20pt; margin: 0 0 2px; }
h2 { font-size: 11.5pt; text-transform: uppercase; letter-spacing: .05em;
     border-bottom: 1px solid #999; margin: 8px 0 3px; padding-bottom: 1px; }
hr { display: none; }
p { margin: 2px 0; } ul { margin: 1px 0 4px 16px; padding: 0; } li { margin: 0; } li p { margin: 0; }
a { color: #111; text-decoration: none; }
"""


# Drafts come from an LLM that reads untrusted postings: no scripts, and nothing loaded from disk or network.
CSP = "default-src 'none'; style-src 'unsafe-inline'"


LETTER_CSS = """
@page { margin: 24mm 24mm; }
body { font-size: 11pt; line-height: 1.45; } p { margin: 0 0 11px; }
"""


_ITEM = re.compile(r"\s*(?:[-*+]|\d+[.)])\s+")


def separate_lists(md_text: str) -> str:
    """Add the blank line that Python-Markdown needs before a list. LLMs often leave it out, and then
    the bullets run together as one paragraph."""
    out: list[str] = []
    for line in md_text.splitlines():
        prev = out[-1] if out else ""
        if _ITEM.match(line) and prev.strip() and not _ITEM.match(prev) and not prev.startswith((" ", "\t")):
            out.append("")
        out.append(line)
    return "\n".join(out)


def to_html(md_text: str, title: str, letter: bool = False) -> str:
    if letter:  # keep "Sincerely," and the name on separate lines
        md_text = re.sub(r"(?m)^(.{1,40},)[ \t]*\n(?=\S)", r"\1  \n", md_text)
    md = markdown.Markdown(extensions=["extra", "sane_lists"])
    md.preprocessors.deregister("html_block")  # raw HTML is shown as text, not rendered
    md.inlinePatterns.deregister("html")
    body = md.convert(separate_lists(md_text))
    return (f"<!doctype html><html><head><meta charset='utf-8'>"
            f'<meta http-equiv="Content-Security-Policy" content="{CSP}">'
            f"<title>{html.escape(title)}</title>"
            f"<style>{CSS}{LETTER_CSS if letter else ''}</style></head><body>{body}</body></html>")


# Text sizes to try for a one-page document. 0.92 is about 9.7 pt; smaller is hard to read.
SCALES = (1.0, 0.96, 0.92)


def count_pages(pdf: bytes) -> int:
    return len(re.findall(rb"/Type\s*/Page\b", pdf))


def pdf_pages(path: Path) -> int | None:
    """Page count, or None if the file is not a PDF."""
    return count_pages(path.read_bytes()) if path.suffix == ".pdf" and path.exists() else None


def to_pdf(html_path: Path, pdf_path: Path, one_page: bool = False) -> bool:
    """Returns False when Playwright or its browser is not installed.
    one_page: use a slightly smaller text size if that makes it fit. It can still be longer."""
    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        return False
    try:
        with sync_playwright() as p:
            browser = p.chromium.launch()
            page = browser.new_page(java_script_enabled=False)
            uri = html_path.resolve().as_uri()
            page.route("**/*", lambda r: r.continue_() if r.request.url == uri else r.abort())
            page.goto(uri)
            for scale in SCALES if one_page else SCALES[:1]:
                pdf = page.pdf(format="A4", print_background=True, scale=scale)
                if count_pages(pdf) <= 1:
                    break
            pdf_path.write_bytes(pdf)
            browser.close()
        return True
    except Exception as e:  # browser binary missing, etc.
        print(f"  PDF skipped: {e.__class__.__name__}: {str(e).splitlines()[0]}")
        return False


def _part(s: str, limit: int) -> str:
    """CamelCase: drop symbols, capitalize each word's first letter, keep the rest as typed."""
    words = re.findall(r"[A-Za-z0-9]+", s or "")
    return "".join(w[0].upper() + w[1:] for w in words)[:limit]


def doc_stem(name: str, position: str, kind: str) -> str:
    """File stem for an uploadable document: <Name>_<Position>_<kind>, e.g. JaneDoe_GameDeveloperIntern_cv."""
    return "_".join(p for p in (_part(name, 40), _part(position, 40), kind) if p)


def find_upload(app_dir: Path, kind: str) -> Path:
    """The file to upload for `kind` ("cv" or "cover_letter"): PDF first, then HTML.
    Matches <name>_<position>_<kind>.* and the legacy <kind>.* names."""
    for ext in ("pdf", "html"):
        hits = sorted(app_dir.glob(f"*_{kind}.{ext}")) or [app_dir / f"{kind}.{ext}"]
        if hits[0].exists():
            return hits[0]
    return app_dir / f"{kind}.html"


def write_doc(md_text: str, out_dir: Path, stem: str, title: str, file_stem: str | None = None,
              one_page: bool = False) -> Path:
    """Writes stem.md (fixed name, read by the dashboard) plus file_stem.html and (if possible) file_stem.pdf.
    file_stem defaults to stem. Returns the best file for upload."""
    file_stem = file_stem or stem
    (out_dir / f"{stem}.md").write_text(md_text)
    html_path = out_dir / f"{file_stem}.html"
    html_path.write_text(to_html(md_text, title, letter=stem == "cover_letter"))
    pdf_path = out_dir / f"{file_stem}.pdf"
    return pdf_path if to_pdf(html_path, pdf_path, one_page) else html_path
