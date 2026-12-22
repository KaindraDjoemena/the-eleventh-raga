"""Markdown -> HTML -> PDF. PDF needs the optional Playwright extra."""

from __future__ import annotations

import html
import re
from pathlib import Path

import markdown

CSS = """
@page { size: A4; margin: 14mm 16mm; }
body { font-family: "Inter", "Helvetica Neue", Arial, sans-serif; font-size: 10.5pt;
       line-height: 1.35; color: #111; max-width: 780px; margin: auto; }
h1 { font-size: 20pt; margin: 0 0 2px; }
h2 { font-size: 11.5pt; text-transform: uppercase; letter-spacing: .05em;
     border-bottom: 1px solid #999; margin: 12px 0 4px; padding-bottom: 1px; }
p { margin: 3px 0; } ul { margin: 2px 0 6px 18px; padding: 0; } li { margin: 1px 0; }
a { color: #111; text-decoration: none; }
"""


# Drafts come from an LLM that reads untrusted postings: no scripts, and nothing loaded from disk or network.
CSP = "default-src 'none'; style-src 'unsafe-inline'"


def to_html(md_text: str, title: str) -> str:
    md = markdown.Markdown(extensions=["extra", "sane_lists"])
    md.preprocessors.deregister("html_block")  # raw HTML is shown as text, not rendered
    md.inlinePatterns.deregister("html")
    body = md.convert(md_text)
    return (f"<!doctype html><html><head><meta charset='utf-8'>"
            f'<meta http-equiv="Content-Security-Policy" content="{CSP}">'
            f"<title>{html.escape(title)}</title>"
            f"<style>{CSS}</style></head><body>{body}</body></html>")


def to_pdf(html_path: Path, pdf_path: Path) -> bool:
    """Returns False when Playwright or its browser is not installed."""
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
            page.pdf(path=str(pdf_path), format="A4", print_background=True)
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


def write_doc(md_text: str, out_dir: Path, stem: str, title: str, file_stem: str | None = None) -> Path:
    """Writes stem.md (fixed name, read by the dashboard) plus file_stem.html and (if possible) file_stem.pdf.
    file_stem defaults to stem. Returns the best file for upload."""
    file_stem = file_stem or stem
    (out_dir / f"{stem}.md").write_text(md_text)
    html_path = out_dir / f"{file_stem}.html"
    html_path.write_text(to_html(md_text, title))
    pdf_path = out_dir / f"{file_stem}.pdf"
    return pdf_path if to_pdf(html_path, pdf_path) else html_path
