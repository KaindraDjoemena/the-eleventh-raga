"""Assisted submit: open the application form, pre-fill it, and let YOU click Submit.

The bot never clicks the final submit button and never touches CAPTCHAs or logins.
Unknown sites just open in the browser with the file paths printed for manual upload.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from urllib.parse import urlsplit

from .core import DATA, is_web_url

# Hosts of known application systems. Any other host needs your OK before the form is filled.
ATS_HOSTS = ("greenhouse.io", "lever.co", "ashbyhq.com", "smartrecruiters.com")


def is_known_ats(url: str) -> bool:
    parts = urlsplit(url)
    host = (parts.hostname or "").lower()
    return parts.scheme == "https" and any(host == h or host.endswith("." + h) for h in ATS_HOSTS)


def _split_name(name: str) -> tuple[str, str]:
    parts = name.split()
    return (parts[0], " ".join(parts[1:])) if len(parts) > 1 else (name, "")


def _try_fill(page, selectors: list[str], value: str) -> bool:
    if not value:
        return False
    for sel in selectors:
        loc = page.locator(sel)
        try:
            if loc.count() and loc.first.is_visible() and not loc.first.input_value():
                loc.first.fill(value)
                return True
        except Exception:
            continue
    return False


def _try_label(page, pattern: str, value: str) -> bool:
    if not value:
        return False
    try:
        loc = page.get_by_label(re.compile(pattern, re.I))
        if loc.count() and loc.first.is_visible() and not loc.first.input_value():
            loc.first.fill(value)
            return True
    except Exception:
        pass
    return False


def _try_upload(page, selectors: list[str], path: Path) -> bool:
    for sel in selectors:
        loc = page.locator(sel)
        try:
            if loc.count():
                loc.first.set_input_files(str(path))
                return True
        except Exception:
            continue
    return False


def fill_form(page, profile: dict, cv: Path, cover_letter_text: str) -> list[str]:
    """Best-effort fill. Returns the list of fields it filled."""
    first, last = _split_name(profile.get("name", ""))
    links = profile.get("links") or {}
    done = []
    fields = [
        ("first name", ["#first_name", "input[name='first_name']", "input[autocomplete='given-name']"], r"^first name", first),
        ("last name", ["#last_name", "input[name='last_name']", "input[autocomplete='family-name']"], r"^last name", last),
        ("full name", ["input[name='name']", "#_systemfield_name"], r"^(full )?name\b", profile.get("name", "")),
        ("email", ["#email", "input[name='email']", "input[type='email']", "#_systemfield_email"], r"e-?mail", profile.get("email", "")),
        ("phone", ["#phone", "input[name='phone']", "input[type='tel']"], r"phone", str(profile.get("phone", ""))),
        ("location", ["input[name='location']", "#candidate-location"], r"^(current )?location|city", profile.get("location", "")),
        ("linkedin", ["input[name='urls[LinkedIn]']"], r"linkedin", links.get("linkedin", "")),
        ("github", ["input[name='urls[GitHub]']"], r"github", links.get("github", "")),
        ("portfolio", ["input[name='urls[Portfolio]']", "input[name='urls[Other]']"], r"portfolio|website|personal site", links.get("portfolio", "")),
    ]
    for label, sels, pat, value in fields:
        if _try_fill(page, sels, value) or _try_label(page, pat, value):
            done.append(label)
    if _try_upload(page, ["#resume", "input[name='resume']", "input[type='file'][id*='resume' i]",
                          "#_systemfield_resume", "input[type='file']"], cv):
        done.append("resume upload")
    if cover_letter_text and (
        _try_fill(page, ["#cover_letter_text", "textarea[name='comments']", "textarea[name*='cover' i]"], cover_letter_text)
        or _try_label(page, r"cover letter|additional information", cover_letter_text)
    ):
        done.append("cover letter")
    return done


def assisted_apply(url: str, profile: dict, cv: Path, cover_letter: Path) -> str:
    """Opens a visible browser. Returns 'applied', 'skipped' or 'later'."""
    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        raise SystemExit("Playwright is missing. Run: uv sync --extra submit && uv run playwright install chromium")

    if not is_web_url(url):
        print(f"  Not a web link, skipped for now: {url!r}")
        return "later"
    letter = cover_letter.read_text() if cover_letter.exists() else ""
    print(f"Opening Chromium for {url}...", flush=True)
    with sync_playwright() as p:
        ctx = p.chromium.launch_persistent_context(str(DATA / "browser-profile"), headless=False,
                                                   viewport=None)
        try:
            page = ctx.pages[0] if ctx.pages else ctx.new_page()
            page.goto(url, wait_until="domcontentloaded")
            # Lever and some Greenhouse pages need a click on "Apply" first; try the obvious button.
            for name in [r"^apply( for this job| now)?$", r"^apply"]:
                btn = page.get_by_role("link", name=re.compile(name, re.I)).or_(
                    page.get_by_role("button", name=re.compile(name, re.I)))
                try:
                    if btn.count() and btn.first.is_visible():
                        btn.first.click()
                        page.wait_for_load_state("domcontentloaded")
                        break
                except Exception:
                    pass
            page.wait_for_timeout(2000)
            filled = []
            if is_known_ats(page.url) or input(
                    f"  Unknown site: {page.url}\n"
                    "  Fill in your contact details and upload your CV here? [y/N]: ").strip().lower() == "y":
                filled = fill_form(page, profile, cv, letter)

            print(f"\n  Filled: {', '.join(filled) or 'nothing'}")
            print(f"  CV file:           {cv}")
            print(f"  Cover letter file: {cover_letter}")
            print("  -> Check every field in the browser, fill the rest, and click Submit YOURSELF.")
            print("     If you see a CAPTCHA or login, handle it yourself or skip this job.")
            ans = input("  Did you submit it? [y]es / [n]o, skip job / [l]ater: ").strip().lower()
        finally:
            try:
                ctx.close()
            except Exception:  # user already closed Chromium
                pass
    return {"y": "applied", "n": "skipped"}.get(ans[:1], "later")


def _cli_main(payload_path: str) -> int:
    """Run assisted_apply in a clean process (no asyncio loop) for intern-dash."""
    data = json.loads(Path(payload_path).read_text())
    result = assisted_apply(data["url"], data["profile"], Path(data["cv"]), Path(data["cover_letter"]))
    Path(data["result_path"]).write_text(result)
    return 0


if __name__ == "__main__":
    sys.exit(_cli_main(sys.argv[1]))
