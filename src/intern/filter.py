"""Cheap rule-based filter and tagging. No LLM."""

from __future__ import annotations

import re

from .core import Job

REGION_WORDS = {
    "id": r"indonesia|jakarta|bandung|surabaya|yogyakarta|jogja|bali|denpasar|semarang|medan|malang|tangerang|bekasi|depok|bogor",
    "sea": r"singapore|malaysia|kuala lumpur|vietnam|ho chi minh|hanoi|thailand|bangkok|philippines|manila|cebu|southeast asia|\bsea\b",
    "asia": r"\bapac\b|\basia\b|hong kong|japan|tokyo|osaka|東京|korea|seoul|taiwan|taipei|china|shanghai|beijing|shenzhen|india|bangalore|bengaluru|hyderabad|mumbai|pune|delhi|australia|sydney|melbourne|new zealand",
    "us-eu": r"united states|\busa?\b|\bu\.s\.|america|canada|toronto|vancouver|montreal|\bbc\b|\bon\b(?=$|[;,)])|united kingdom|\buk\b|england|london|germany|berlin|munich|netherlands|amsterdam|france|paris|spain|ireland|dublin|poland|warsaw|portugal|lisbon|sweden|switzerland|zurich|europe|\beu\b|emea|brazil|são paulo|"
             r"\bnyc\b|new york|\bsf\b|san francisco|los angeles|san jose|san mateo|san diego|palo alto|mountain view|sunnyvale|santa clara|redwood city|menlo park|berkeley|oakland|seattle|bellevue|redmond|austin|dallas|houston|boston|chicago|denver|atlanta|miami|pittsburgh|philadelphia|washington|boise|minneapolis|salt lake|phoenix|portland|detroit|"
             r"california|texas|florida|minnesota|carolina|virginia|massachusetts|illinois|colorado|georgia|ohio|michigan|louisiana|any spacex site|"
             r"\b(?:al|ak|az|ar|ca|co|ct|de|fl|ga|hi|il|in|ia|ks|ky|la|me|md|ma|mi|mn|ms|mo|mt|ne|nv|nh|nj|nm|ny|nc|nd|oh|ok|or|pa|ri|sc|sd|tn|tx|ut|vt|va|wa|wv|wi|wy|dc)\b(?=$|[;,)])",
}
GLOBAL_REMOTE = r"worldwide|anywhere|global|^remote\W*$|^remote \((worldwide|global|anywhere)\)$"


def words(keywords: list[str]) -> re.Pattern:
    alt = "|".join(re.escape(k) for k in sorted(keywords, key=len, reverse=True))
    return re.compile(rf"(?<![a-z0-9])(?:{alt})(?![a-z0-9])", re.I)


class Filter:
    def __init__(self, cfg: dict):
        self.intern = words(cfg["intern_patterns"])
        self.roles = {name: words(kws) for name, kws in cfg["roles"].items()}
        self.exclude = words(cfg["exclude_title"]) if cfg.get("exclude_title") else None
        self.block = {c.lower() for c in cfg.get("blocklist_companies") or []}
        self.regions_exclude = set(cfg.get("regions_exclude") or [])
        self.only_remote_outside_id = bool(cfg.get("only_remote_outside_id", False))

    def regions(self, job: Job) -> list[str]:
        loc = job.location.lower()
        tags = [r for r, pat in REGION_WORDS.items() if re.search(pat, loc)]
        if job.remote:
            if re.search(GLOBAL_REMOTE, loc.strip()) or not loc.strip():
                tags.append("remote-global")
            elif {"id", "sea", "asia"} & set(tags):
                tags.append("remote-asia")
            else:
                tags.append("remote-restricted")
        return tags or ["other"]

    def check(self, job: Job) -> tuple[bool, str, list[str], list[str]]:
        """Returns (keep, drop_reason, roles, regions)."""
        regions = self.regions(job)
        tag_text = " ".join(job.tags)
        is_intern = self.intern.search(job.title) or re.search(r"\bintern(ship)?\b", tag_text, re.I)
        if not is_intern:
            return False, "not an internship", [], regions
        if job.company.lower() in self.block:
            return False, "blocklisted company", [], regions
        if self.exclude and self.exclude.search(job.title):
            return False, "excluded title", [], regions
        roles = [name for name, pat in self.roles.items()
                 if pat.search(job.title) or pat.search(tag_text)]
        if not roles:
            return False, "no matching role", [], regions
        if self.regions_exclude and set(regions) <= self.regions_exclude:
            return False, "excluded region", roles, regions
        if self.only_remote_outside_id and not job.remote and "id" not in regions:
            return False, "non-remote outside Indonesia", roles, regions
        return True, "", roles, regions
