"""Source adapters. Each returns a list of Job in the same shape."""

from __future__ import annotations

import html
import re
import time
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime

import httpx

from .core import Job, env

UA = {"User-Agent": "intern-pipeline/0.1 (personal job search)"}


def plain(text: str | None) -> str:
    """HTML to plain text, good enough for scoring."""
    text = html.unescape(text or "")
    text = re.sub(r"<(br|/p|/div|/li|/h\d)[^>]*>", "\n", text, flags=re.I)
    text = re.sub(r"<[^>]+>", " ", text)
    text = html.unescape(text)
    return re.sub(r"[ \t\xa0]+", " ", re.sub(r"\n\s*\n+", "\n\n", text)).strip()


def ts(epoch) -> str:
    try:
        epoch = float(epoch)
        if epoch > 1e12:
            epoch /= 1000
        return datetime.fromtimestamp(epoch, timezone.utc).isoformat(timespec="seconds")
    except (TypeError, ValueError):
        return ""


def is_remote(*texts: str) -> bool:
    return any(re.search(r"\bremote\b|anywhere|worldwide", t or "", re.I) for t in texts)


# ---------- keyword / aggregator sources ----------

def remotive(http: httpx.Client, cfg: dict) -> list[Job]:
    jobs = []
    for q in cfg.get("queries", ["intern"]):
        data = http.get("https://remotive.com/api/remote-jobs", params={"search": q}).json()
        for j in data.get("jobs", []):
            jobs.append(Job(
                source="remotive", title=j["title"], company=j["company_name"].strip(),
                url=j["url"], location=j.get("candidate_required_location") or "Remote",
                remote=True, description=plain(j.get("description")),
                posted_at=j.get("publication_date", ""),
                tags=[j.get("category", ""), j.get("job_type", ""), *(j.get("tags") or [])],
            ))
    return jobs


def arbeitnow(http: httpx.Client, cfg: dict) -> list[Job]:
    jobs = []
    for page in range(1, cfg.get("pages", 3) + 1):
        data = http.get("https://www.arbeitnow.com/api/job-board-api", params={"page": page}).json()
        for j in data.get("data", []):
            jobs.append(Job(
                source="arbeitnow", title=j["title"], company=j["company_name"], url=j["url"],
                location=j.get("location", ""), remote=bool(j.get("remote")),
                description=plain(j.get("description")), posted_at=ts(j.get("created_at")),
                tags=[*(j.get("tags") or []), *(j.get("job_types") or [])],
            ))
        if not data.get("links", {}).get("next"):
            break
    return jobs


def himalayas(http: httpx.Client, cfg: dict) -> list[Job]:
    jobs = []
    for q in cfg.get("queries", ["intern"]):
        data = http.get("https://himalayas.app/jobs/api/search", params={"q": q}).json()
        for j in data.get("jobs", []):
            locs = j.get("locationRestrictions") or []
            jobs.append(Job(
                source="himalayas", title=j["title"], company=j["companyName"],
                url=j.get("guid") or j["applicationLink"], apply_url=j.get("applicationLink", ""),
                location="Remote" + (f" ({', '.join(locs)})" if locs else " (Worldwide)"),
                remote=True, description=plain(j.get("description")), posted_at=ts(j.get("pubDate")),
                tags=[j.get("employmentType", ""), *(j.get("categories") or []),
                      *(j.get("parentCategories") or [])],
            ))
    return jobs


def simplify(http: httpx.Client, cfg: dict) -> list[Job]:
    jobs = []
    for repo in cfg.get("repos", []):
        url = f"https://raw.githubusercontent.com/{repo}/dev/.github/scripts/listings.json"
        for j in http.get(url, timeout=120).json():
            if not (j.get("active") and j.get("is_visible", True)):
                continue
            locs = j.get("locations") or []
            title = j["title"]
            if not re.search(r"intern|co-?op", title, re.I):  # the whole list is internships
                title += " Intern"
            jobs.append(Job(
                source="simplify", title=title, company=j["company_name"], url=j["url"],
                location="; ".join(locs), remote=is_remote(*locs), posted_at=ts(j.get("date_posted")),
                tags=[j.get("category", ""), *(j.get("terms") or []),
                      f"sponsorship:{j.get('sponsorship', '')}"],
            ))
    return jobs


def jobicy(http: httpx.Client, cfg: dict) -> list[Job]:
    jobs = []
    tags = cfg.get("tags") or ["intern"]
    for tag in tags:
        params = {"count": cfg.get("count", 50)}
        if tag:
            params["tag"] = tag
        data = http.get("https://jobicy.com/api/v2/remote-jobs", params=params).json()
        for j in data.get("jobs", []):
            geo = j.get("jobGeo") or "Worldwide"
            jobs.append(Job(
                source="jobicy", title=plain(j.get("jobTitle", "")),
                company=plain(j.get("companyName", "?")), url=j["url"],
                location=f"Remote ({geo})" if "remote" not in geo.lower() else geo,
                remote=True,
                description=plain(j.get("jobDescription") or j.get("jobExcerpt")),
                posted_at=j.get("pubDate", ""),
                tags=[*(j.get("jobIndustry") or []), *(j.get("jobType") or []), j.get("jobLevel", "")],
            ))
    return jobs


def remoteok(http: httpx.Client, cfg: dict) -> list[Job]:
    data = http.get("https://remoteok.com/api").json()
    jobs = []
    for j in data:
        if not isinstance(j, dict) or not j.get("position"):
            continue
        loc = j.get("location") or "Worldwide"
        jobs.append(Job(
            source="remoteok", title=plain(j["position"]), company=plain(j.get("company", "?")),
            url=j.get("url") or j.get("apply_url", ""), apply_url=j.get("apply_url", ""),
            location=f"Remote ({loc})" if "remote" not in loc.lower() else loc,
            remote=True, description=plain(j.get("description")),
            posted_at=j.get("date") or ts(j.get("epoch")),
            tags=list(j.get("tags") or []),
        ))
    return jobs


def wwr(http: httpx.Client, cfg: dict) -> list[Job]:
    root = ET.fromstring(http.get("https://weworkremotely.com/remote-jobs.rss").text)
    jobs = []
    for it in root.findall("./channel/item"):
        raw_title = (it.findtext("title") or "").strip()
        company, title = raw_title.split(": ", 1) if ": " in raw_title else ("?", raw_title)
        region = (it.findtext("region") or "Worldwide").strip()
        pub = (it.findtext("pubDate") or "").strip()
        try:
            posted = parsedate_to_datetime(pub).astimezone(timezone.utc).isoformat(timespec="seconds")
        except Exception:
            posted = ""
        skills = [s.strip() for s in (it.findtext("skills") or "").split(",") if s.strip()]
        jobs.append(Job(
            source="wwr", title=plain(title), company=plain(company),
            url=(it.findtext("link") or it.findtext("guid") or "").strip(),
            location=f"Remote ({region})" if "remote" not in region.lower() else region,
            remote=True, description=plain(it.findtext("description")),
            posted_at=posted,
            tags=[it.findtext("category") or "", it.findtext("type") or "", *skills],
        ))
    return jobs


def adzuna(http: httpx.Client, cfg: dict) -> list[Job]:
    app_id, key = env("ADZUNA_APP_ID"), env("ADZUNA_APP_KEY")
    if not (app_id and key):
        raise SkipSource("ADZUNA_APP_ID / ADZUNA_APP_KEY not set")
    jobs = []
    for country in cfg.get("countries", ["gb"]):
        r = http.get(f"https://api.adzuna.com/v1/api/jobs/{country}/search/1", params={
            "app_id": app_id, "app_key": key, "results_per_page": 50, "what_or": "intern internship",
            "max_days_old": cfg.get("max_days_old", 30), "content-type": "application/json",
        })
        r.raise_for_status()
        for j in r.json().get("results", []):
            loc = (j.get("location") or {}).get("display_name", "")
            jobs.append(Job(
                source="adzuna", title=plain(j["title"]),
                company=(j.get("company") or {}).get("display_name", "?"), url=j["redirect_url"],
                location=f"{loc} ({country.upper()})", remote=is_remote(j["title"], loc),
                description=plain(j.get("description")), posted_at=j.get("created", ""),
                tags=[(j.get("category") or {}).get("label", "")],
            ))
    return jobs


def jooble(http: httpx.Client, cfg: dict) -> list[Job]:
    key = env("JOOBLE_API_KEY")
    if not key:
        raise SkipSource("JOOBLE_API_KEY not set")
    delay = float(cfg.get("delay_seconds", 1.2))
    pairs = [(loc, kw) for loc in cfg.get("locations", [""]) for kw in cfg.get("keywords", ["intern"])]
    jobs = []
    for idx, (loc, kw) in enumerate(pairs):
        if idx > 0 and delay > 0:
            time.sleep(delay)
        r = http.post(f"https://jooble.org/api/{key}", json={"keywords": kw, "location": loc})
        if r.status_code == 429:
            break  # rate-limited: return whatever jobs were already collected
        r.raise_for_status()
        for j in r.json().get("jobs", []):
            jobs.append(Job(
                source="jooble", title=plain(j["title"]), company=j.get("company") or "?",
                url=j["link"], location=j.get("location") or loc,
                remote=is_remote(j.get("location", ""), j["title"]),
                description=plain(j.get("snippet")), posted_at=j.get("updated", ""),
                tags=[j.get("type") or ""],
            ))
    return jobs


# ---------- ATS boards (per company) ----------

def greenhouse(http: httpx.Client, slug: str) -> list[Job]:
    r = http.get(f"https://boards-api.greenhouse.io/v1/boards/{slug}/jobs", params={"content": "true"})
    r.raise_for_status()
    return [Job(
        source="greenhouse", title=j["title"], company=j.get("company_name") or slug,
        url=j["absolute_url"], location=(j.get("location") or {}).get("name", ""),
        remote=is_remote((j.get("location") or {}).get("name", "")),
        description=plain(j.get("content")), posted_at=j.get("first_published") or j.get("updated_at", ""),
        tags=[d["name"] for d in j.get("departments", [])],
    ) for j in r.json().get("jobs", [])]


def lever(http: httpx.Client, slug: str) -> list[Job]:
    r = http.get(f"https://api.lever.co/v0/postings/{slug}", params={"mode": "json"})
    r.raise_for_status()
    out = []
    for j in r.json():
        cat = j.get("categories") or {}
        desc = "\n\n".join([j.get("descriptionPlain") or plain(j.get("description")),
                            *(f"{x['text']}\n{plain(x['content'])}" for x in j.get("lists", [])),
                            j.get("additionalPlain", "")])
        out.append(Job(
            source="lever", title=j["text"], company=slug, url=j["hostedUrl"],
            apply_url=j.get("applyUrl", ""), location=cat.get("location", ""),
            remote=j.get("workplaceType") == "remote" or is_remote(cat.get("location", "")),
            description=desc.strip(), posted_at=ts(j.get("createdAt")),
            tags=[cat.get("team", ""), cat.get("department", ""), cat.get("commitment", "")],
        ))
    return out


def ashby(http: httpx.Client, slug: str) -> list[Job]:
    r = http.get(f"https://api.ashbyhq.com/posting-api/job-board/{slug}")
    r.raise_for_status()
    out = []
    for j in r.json().get("jobs", []):
        if not j.get("isListed", True):
            continue
        locs = [j.get("location", "")] + [x.get("location", "") for x in j.get("secondaryLocations") or []]
        out.append(Job(
            source="ashby", title=j["title"].strip(), company=slug, url=j["jobUrl"],
            apply_url=j.get("applyUrl", ""), location="; ".join(filter(None, locs)),
            remote=bool(j.get("isRemote")) or is_remote(*locs),
            description=j.get("descriptionPlain") or plain(j.get("descriptionHtml")),
            posted_at=j.get("publishedAt", ""),
            tags=[j.get("department", ""), j.get("team", ""), j.get("employmentType", "")],
        ))
    return out


_SR_INTERN = re.compile(r"\b(intern|interns|internship|co-?op|coop|trainee|apprentice|magang|werkstudent|praktikum)\b", re.I)
_SR_SECTIONS = ("companyDescription", "jobDescription", "qualifications", "additionalInformation")


def smartrecruiters(http: httpx.Client, slug: str) -> list[Job]:
    """Public SmartRecruiters postings. Detail calls only for internship-looking postings."""
    items: list[dict] = []
    offset, total = 0, 0
    while True:
        r = http.get(f"https://api.smartrecruiters.com/v1/companies/{slug}/postings",
                     params={"limit": 100, "offset": offset})
        r.raise_for_status()
        data = r.json()
        total = min(data.get("totalFound", 0), 500)
        page = data.get("content") or []
        items += page
        offset += 100
        if not page or offset >= total:
            break

    out = []
    for j in items:
        loc = j.get("location") or {}
        full_loc = loc.get("fullLocation") or ", ".join(filter(None, [loc.get("city"), loc.get("country")]))
        kind = (j.get("typeOfEmployment") or {}).get("label", "")
        level = (j.get("experienceLevel") or {}).get("label", "")
        url, desc = f"https://jobs.smartrecruiters.com/{slug}/{j['id']}", ""
        if _SR_INTERN.search(f"{j['name']} {kind} {level}") and j.get("ref"):
            try:
                d = http.get(j["ref"])
                d.raise_for_status()
                d = d.json()
                url = d.get("postingUrl") or url
                secs = (d.get("jobAd") or {}).get("sections") or {}
                desc = "\n\n".join(plain(secs[k].get("text")) for k in _SR_SECTIONS if secs.get(k))
            except (httpx.HTTPError, ValueError):
                pass
        out.append(Job(
            source="smartrecruiters", title=j["name"], company=(j.get("company") or {}).get("name") or slug,
            url=url, location=full_loc,
            remote=bool(loc.get("remote")) or is_remote(full_loc, j["name"]),
            description=desc, posted_at=j.get("releasedDate", ""),
            tags=[(j.get("department") or {}).get("label", ""), kind, level],
        ))
    return out


def _extract_hirebase_items(payload) -> list[dict]:
    """Pull the job list out of a Firecrawl Alexandria response, whatever its wrapping."""
    if not isinstance(payload, dict):
        raise RuntimeError(f"unexpected Firecrawl response: {str(payload)[:200]}")
    if payload.get("success") is False or payload.get("error"):
        err = payload.get("error")
        err = err if isinstance(err, dict) else {"message": err or payload.get("message")}
        raise RuntimeError(f"Firecrawl error {err.get('code', '')}: {err.get('message', payload)}".strip())
    def find(n, depth=0):
        if isinstance(n, dict):
            if n.get("error"):
                e = n["error"] if isinstance(n["error"], dict) else {"message": n["error"]}
                raise RuntimeError(f"Alexandria error {e.get('code', '')}: {e.get('message', '')}".strip())
            for key in ("jobs", "results", "items"):
                if isinstance(n.get(key), list):
                    return n[key]
            children = [n[k] for k in ("data", "alexandria") if k in n]
        else:
            children = n if isinstance(n, list) else []
        if depth < 5:
            for c in children:
                found = find(c, depth + 1)
                if found is not None:
                    return found
        return None

    return find(payload) or []


def _first(d: dict, *keys, default=""):
    for k in keys:
        v = d.get(k)
        if v:
            return v
    return default


def _hirebase_job(j: dict, query: dict) -> Job:
    comp = _first(j, "company_name", "company")
    if isinstance(comp, dict):
        comp = comp.get("name", "")
    locs = j.get("locations")
    if j.get("location_raw"):
        loc = j["location_raw"]
    elif isinstance(locs, list) and locs:
        loc = "; ".join(
            l if isinstance(l, str) else ", ".join(str(l[k]) for k in ("city", "region", "state", "country") if l.get(k))
            for l in locs)
    else:
        loc = _first(j, "location")
        loc = loc if isinstance(loc, str) else str(loc)
    countries = [g.get("country", "") for g in query.get("geo_locations") or [] if isinstance(g, dict)]
    for c in countries:
        if c and c.lower() not in loc.lower():
            loc = f"{loc}, {c}".strip(", ")
    title = _first(j, "job_title", "title", "name")
    ltype = str(j.get("location_type") or "")
    skills = j.get("skills") or j.get("categories") or []
    return Job(
        source="firecrawl", title=title, company=comp or "?",
        url=_first(j, "application_link", "apply_url", "job_url", "url"), location=loc,
        remote=ltype.lower() == "remote" or bool(j.get("is_remote")) or is_remote(loc, title),
        description=plain(_first(j, "description", "job_description", "requirements_summary")),
        posted_at=str(_first(j, "date_posted", "posted_at", "created_at")),
        tags=[query.get("name", ""), str(j.get("job_type") or ""),
              *(s if isinstance(s, str) else str(s.get("name", "")) for s in skills)],
    )


def firecrawl(http: httpx.Client, cfg: dict) -> list[Job]:
    key = env("FIRECRAWL_API_KEY")
    if not key:
        raise SkipSource("FIRECRAWL_API_KEY not set")
    jobs = []
    for q in cfg.get("queries", []):
        opts = {k: v for k, v in q.items() if k != "name"}
        opts.setdefault("days_ago", cfg.get("days_ago", 14))
        opts.setdefault("limit", cfg.get("limit", 25))
        opts.setdefault("hide_recruiting_agencies", "true")
        r = http.post("https://api.firecrawl.dev/v2/scrape",
                      headers={"Authorization": f"Bearer {key}"}, timeout=120,
                      json={"alexandria": {"provider": "hirebase", "capability": "jobs/search", "options": opts}})
        if r.status_code >= 400:
            raise RuntimeError(f"HTTP {r.status_code}: {r.text[:200]}")
        for j in _extract_hirebase_items(r.json()):
            job = _hirebase_job(j, q)
            if job.title and job.url:
                jobs.append(job)
    return jobs


class SkipSource(Exception):
    """Source is not configured (for example, no API key)."""


KEYWORD_SOURCES = {
    "remotive": remotive, "arbeitnow": arbeitnow, "himalayas": himalayas,
    "jobicy": jobicy, "remoteok": remoteok, "wwr": wwr,
    "simplify": simplify, "adzuna": adzuna, "jooble": jooble, "firecrawl": firecrawl,
}
ATS = {"greenhouse": greenhouse, "lever": lever, "ashby": ashby,
       "smartrecruiters": smartrecruiters}

# Company discovery: ATS board links inside any posting URL or description.
ATS_PATTERNS = {
    "greenhouse": re.compile(r"(?:boards|job-boards)(?:\.eu)?\.greenhouse\.io/(?:embed/job_board\?for=)?([A-Za-z0-9_-]+)"),
    "lever": re.compile(r"jobs\.(?:eu\.)?lever\.co/([A-Za-z0-9_.-]+)"),
    "ashby": re.compile(r"jobs\.ashbyhq\.com/([A-Za-z0-9_.%-]+)"),
    "smartrecruiters": re.compile(r"jobs\.smartrecruiters\.com/([A-Za-z0-9_.-]+)"),
}
_NOT_SLUGS = {"embed", "v1", "jobs", "api", "job_board", "search",
              "oneclick-ui", "companies", "company"}


def discover(*texts: str) -> set[tuple[str, str]]:
    found = set()
    for text in texts:
        for ats, pat in ATS_PATTERNS.items():
            for slug in pat.findall(text or ""):
                slug = slug.strip(".").lower()
                if slug and slug not in _NOT_SLUGS:
                    found.add((ats, slug))
    return found


def client() -> httpx.Client:
    return httpx.Client(headers=UA, timeout=45, follow_redirects=True)
