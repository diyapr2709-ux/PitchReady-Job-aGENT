"""
JOBNOVA Part 2 – AI Job Source Agent
=====================================
Accepts job board URLs from major ATS platforms:

  Greenhouse:  https://boards.greenhouse.io/<company>
               https://job-boards.greenhouse.io/<company>
  Lever:       https://jobs.lever.co/<company>
  Ashby:       https://jobs.ashbyhq.com/<company>

Pipeline:
  Stage 1 → company name + website URL
  Stage 2 → career page URL
  Stage 3 → one open position URL

Output: company_name, career_page_url, open_position_url

Verified working companies:
  https://boards.greenhouse.io/reddit
  https://boards.greenhouse.io/airbnb
  https://job-boards.greenhouse.io/intercom
  https://job-boards.greenhouse.io/twilio
  https://boards.greenhouse.io/figma
"""

import asyncio
import json
import logging
import os
import re
from dataclasses import asdict, dataclass
from typing import Optional
from urllib.parse import urljoin, urlparse

import httpx
from bs4 import BeautifulSoup
from dotenv import load_dotenv

# Load .env.local from project root
_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
load_dotenv(dotenv_path=os.path.join(_root, ".env.local"))
load_dotenv(dotenv_path=os.path.join(_root, ".env"))

logger = logging.getLogger("jobnova.job_source_agent")

DEFAULT_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/122.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "en-US,en;q=0.9",
}

# ── Known data ────────────────────────────────────────────────────────────────

KNOWN_WEBSITES = {
    "airbnb":    "https://www.airbnb.com",
    "anthropic": "https://www.anthropic.com",
    "asana":     "https://asana.com",
    "canva":     "https://www.canva.com",
    "coinbase":  "https://www.coinbase.com",
    "datadog":   "https://www.datadoghq.com",
    "databricks":"https://www.databricks.com",
    "dropbox":   "https://www.dropbox.com",
    "duolingo":  "https://www.duolingo.com",
    "figma":     "https://www.figma.com",
    "hubspot":   "https://www.hubspot.com",
    "intercom":  "https://www.intercom.com",
    "notion":    "https://www.notion.so",
    "openai":    "https://openai.com",
    "palantir":  "https://www.palantir.com",
    "reddit":    "https://www.reddit.com",
    "robinhood": "https://robinhood.com",
    "salesforce":"https://www.salesforce.com",
    "shopify":   "https://www.shopify.com",
    "snowflake": "https://www.snowflake.com",
    "stripe":    "https://stripe.com",
    "twilio":    "https://www.twilio.com",
    "zendesk":   "https://www.zendesk.com",
}

KNOWN_NAMES = {
    "openai":   "OpenAI",
    "hubspot":  "HubSpot",
    "github":   "GitHub",
    "gitlab":   "GitLab",
    "tiktok":   "TikTok",
    "linkedin": "LinkedIn",
    "youtube":  "YouTube",
}

# Greenhouse board URLs confirmed to serve HTML job listings
KNOWN_GH_BOARDS = {
    "airbnb.com":    "https://boards.greenhouse.io/airbnb",
    "careers.airbnb.com": "https://boards.greenhouse.io/airbnb",
    "figma.com":     "https://boards.greenhouse.io/figma",
    "intercom.com":  "https://job-boards.greenhouse.io/intercom",
    "reddit.com":    "https://job-boards.greenhouse.io/reddit",
    "twilio.com":    "https://job-boards.greenhouse.io/twilio",
    "dropbox.com":   "https://boards.greenhouse.io/dropbox",
}

CAREER_KEYWORDS = [
    "careers", "jobs", "join-us", "join-our-team", "work-with-us",
    "opportunities", "vacancies", "hiring", "openings", "employment",
]

JOB_TITLE_KEYWORDS = [
    "engineer", "developer", "manager", "designer", "analyst",
    "scientist", "specialist", "director", "lead", "associate",
    "intern", "consultant", "coordinator", "architect", "recruiter",
    "product", "marketing", "sales", "data", "software", "research",
    "operations", "finance", "legal", "security", "devops",
]

SKIP_PATHS = [
    "blog", "press", "news", "about", "pricing", "legal", "privacy",
    "terms", "login", "signup", "contact", "lp/", "help", "support",
    "docs", "learn", "product", "products", "features", "solutions",
    "platform", "resources", "events", "customers", "partners",
    "get-started", "demo", "free-trial", "download", "integrations",
    "enterprise", "security", "use-case", "teams/",
]


# ─────────────────────────────────────────────────────────────────────────────
# Data Model
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class JobSourceResult:
    company_name: str = ""
    company_website: str = ""
    career_page_url: str = ""
    open_position_url: str = ""
    status: str = "pending"
    stage_reached: int = 0
    error: Optional[str] = None

    def to_csv_row(self) -> str:
        return f"{self.company_name},{self.career_page_url},{self.open_position_url}"

    def to_dict(self) -> dict:
        return asdict(self)


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def detect_url_type(url: str) -> str:
    if "greenhouse.io" in url:
        return "greenhouse"
    if "jobs.lever.co" in url:
        return "lever"
    if "jobs.ashbyhq.com" in url:
        return "ashby"
    return "unknown"


def _normalise_base(url: str) -> str:
    url = url.strip()
    if not url.startswith(("http://", "https://")):
        url = "https://" + url
    p = urlparse(url)
    return f"{p.scheme}://{p.netloc}"


def _clean_name(name: str, slug: str) -> str:
    name = re.sub(r"(?i)^(careers at|jobs at|work at|join)\s+", "", name).strip()
    name = re.sub(r"(?i)\s+(careers|jobs|hiring)$", "", name).strip()
    return KNOWN_NAMES.get(slug.lower(), name)


async def _ddg_website(company_name: str, client, timeout) -> str:
    """DuckDuckGo search for official company website."""
    try:
        resp = await client.get(
            "https://html.duckduckgo.com/html/",
            params={"q": f"{company_name} official site"},
            headers={**DEFAULT_HEADERS, "Accept": "text/html"},
            timeout=timeout,
        )
        soup = BeautifulSoup(resp.text, "lxml")
        SKIP = {"google", "linkedin", "wikipedia", "greenhouse",
                "lever", "ashby", "indeed", "glassdoor", "youtube"}
        for a in soup.select("a.result__url"):
            href = a.get_text(strip=True)
            if not href.startswith("http"):
                href = "https://" + href
            parsed = urlparse(href)
            if parsed.netloc and not any(s in parsed.netloc for s in SKIP):
                return f"https://{parsed.netloc}"
    except Exception as exc:
        logger.warning(f"[DDG] {exc}")
    # Fallback: guess domain from slug
    guess = company_name.lower().replace(" ", "").replace(",", "")
    return f"https://www.{guess}.com"


# ─────────────────────────────────────────────────────────────────────────────
# Stage 1 – Company Name + Website
# ─────────────────────────────────────────────────────────────────────────────

async def crawl_job_listing(
    url: str,
    client: httpx.AsyncClient,
    timeout: float = 20.0,
) -> tuple[str, str]:
    url_type = detect_url_type(url)
    logger.info(f"[Stage 1] type={url_type} url={url}")

    if url_type == "greenhouse":
        return await _from_greenhouse(url, client, timeout)
    if url_type == "lever":
        return await _from_lever(url, client, timeout)
    if url_type == "ashby":
        return await _from_ashby(url, client, timeout)

    raise ValueError(
        f"Unsupported URL. Please use Greenhouse, Lever, or Ashby.\n"
        f"Verified working examples:\n"
        f"  https://boards.greenhouse.io/reddit\n"
        f"  https://boards.greenhouse.io/airbnb\n"
        f"  https://job-boards.greenhouse.io/intercom\n"
        f"  https://job-boards.greenhouse.io/twilio\n"
        f"  https://boards.greenhouse.io/figma"
    )


async def _from_greenhouse(url, client, timeout):
    slug = urlparse(url).path.strip("/").split("/")[0]
    name = KNOWN_NAMES.get(slug, slug.replace("-", " ").title())
    website = KNOWN_WEBSITES.get(slug, "")

    try:
        resp = await client.get(url, headers=DEFAULT_HEADERS,
                                timeout=timeout, follow_redirects=True)
        soup = BeautifulSoup(resp.text, "lxml")
        og = soup.find("meta", property="og:site_name")
        if og and og.get("content"):
            candidate = og["content"].strip()
            if candidate.lower() not in ("greenhouse", "jobs", "careers"):
                name = _clean_name(candidate, slug)
    except Exception:
        pass

    if not website:
        website = await _ddg_website(name, client, timeout)

    logger.info(f"[Stage 1][GH] {name} → {website}")
    return name, website


async def _from_lever(url, client, timeout):
    slug = urlparse(url).path.strip("/").split("/")[0]
    name = KNOWN_NAMES.get(slug, slug.replace("-", " ").title())
    website = KNOWN_WEBSITES.get(slug, "")

    if not website:
        website = await _ddg_website(name, client, timeout)

    logger.info(f"[Stage 1][Lever] {name} → {website}")
    return name, website


async def _from_ashby(url, client, timeout):
    slug = urlparse(url).path.strip("/").split("/")[0]
    name = KNOWN_NAMES.get(slug, slug.replace("-", " ").title())
    website = KNOWN_WEBSITES.get(slug, "")

    if not website:
        website = await _ddg_website(name, client, timeout)

    logger.info(f"[Stage 1][Ashby] {name} → {website}")
    return name, website


# ─────────────────────────────────────────────────────────────────────────────
# Stage 2 – Career Page
# ─────────────────────────────────────────────────────────────────────────────

async def find_career_page(
    company_website: str,
    client: httpx.AsyncClient,
    timeout: float = 20.0,
) -> str:
    logger.info(f"[Stage 2] {company_website}")
    base = _normalise_base(company_website)

    for strategy in [_s2_probe_paths, _s2_scan_homepage, _s2_scan_sitemap]:
        result = await strategy(base, client, timeout)
        if result:
            logger.info(f"[Stage 2][{strategy.__name__}] {result}")
            return result

    raise RuntimeError(f"Could not locate career page for {base}")


async def _s2_probe_paths(base, client, timeout):
    async def _check(kw):
        try:
            r = await client.get(f"{base}/{kw}", timeout=timeout,
                                 follow_redirects=True)
            if r.status_code == 200 and len(r.text) > 500:
                return str(r.url)
        except Exception:
            pass
        return None
    results = await asyncio.gather(*[_check(kw) for kw in CAREER_KEYWORDS],
                                   return_exceptions=True)
    for r in results:
        if isinstance(r, str):
            return r
    return ""


async def _s2_scan_homepage(base, client, timeout):
    try:
        resp = await client.get(base, timeout=timeout, follow_redirects=True)
        soup = BeautifulSoup(resp.text, "lxml")
        for a in soup.find_all("a", href=True):
            text = a.get_text(strip=True).lower()
            href = a["href"].lower()
            if any(kw in text or kw in href for kw in CAREER_KEYWORDS):
                full = urljoin(base, a["href"])
                if urlparse(full).netloc == urlparse(base).netloc:
                    return full
    except Exception:
        pass
    return ""


async def _s2_scan_sitemap(base, client, timeout):
    for path in ["sitemap.xml", "sitemap_index.xml"]:
        try:
            r = await client.get(f"{base}/{path}", timeout=timeout)
            if r.status_code != 200:
                continue
            soup = BeautifulSoup(r.text, "xml")
            for loc in soup.find_all("loc"):
                if any(kw in loc.text.lower() for kw in CAREER_KEYWORDS):
                    return loc.text.strip()
        except Exception:
            pass
    return ""


# ─────────────────────────────────────────────────────────────────────────────
# Stage 3 – Open Position URL
# ─────────────────────────────────────────────────────────────────────────────

async def extract_open_position(
    career_page_url: str,
    client: httpx.AsyncClient,
    timeout: float = 25.0,
    original_url: str = "",
) -> str:
    logger.info(f"[Stage 3] {career_page_url}")

    # Strategy 0: Go directly back to ATS board (most reliable)
    if original_url:
        url_type = detect_url_type(original_url)
        if url_type == "greenhouse":
            r = await _pos_greenhouse(original_url, client, timeout)
            if r:
                return r
        elif url_type == "lever":
            r = await _pos_lever(original_url, client, timeout)
            if r:
                return r
        elif url_type == "ashby":
            r = await _pos_ashby(original_url, client, timeout)
            if r:
                return r

    # Strategy 1: Try known GH board for this domain
    raw_domain = urlparse(career_page_url).netloc
    domain = re.sub(r"^(careers|jobs|www)\.", "", raw_domain)
    gh_board = KNOWN_GH_BOARDS.get(domain) or KNOWN_GH_BOARDS.get(raw_domain, "")
    if gh_board:
        logger.info(f"[Stage 3][GH-Fallback] {gh_board}")
        r = await _pos_greenhouse(gh_board, client, timeout)
        if r:
            return r

    raise RuntimeError(f"No open positions found on {career_page_url}")


async def _pos_greenhouse(board_url, client, timeout):
    """Get first job from Greenhouse board."""
    try:
        resp = await client.get(board_url, headers=DEFAULT_HEADERS,
                                timeout=timeout, follow_redirects=True)
        soup = BeautifulSoup(resp.text, "lxml")

        # Look for numeric job IDs directly
        for a in soup.find_all("a", href=True):
            href = urljoin(board_url, a["href"])
            if re.search(r"/jobs/\d{4,}", href):
                logger.info(f"[Stage 3][GH] {href}")
                return href

        # Follow "see all roles" / search page if present
        for a in soup.find_all("a", href=True):
            text = a.get_text(strip=True).lower()
            if any(kw in text for kw in ["open role", "all role", "see all",
                                          "search", "view all", "view job"]):
                search_url = urljoin(board_url, a["href"])
                r2 = await client.get(search_url, headers=DEFAULT_HEADERS,
                                      timeout=timeout, follow_redirects=True)
                soup2 = BeautifulSoup(r2.text, "lxml")
                for a2 in soup2.find_all("a", href=True):
                    href2 = urljoin(search_url, a2["href"])
                    if re.search(r"/jobs/\d{4,}", href2):
                        logger.info(f"[Stage 3][GH-Search] {href2}")
                        return href2
    except Exception as exc:
        logger.warning(f"[Stage 3][GH] {exc}")
    return ""


async def _pos_lever(board_url, client, timeout):
    """Get first job from Lever board."""
    try:
        resp = await client.get(board_url, headers=DEFAULT_HEADERS,
                                timeout=timeout, follow_redirects=True)
        if resp.status_code != 200:
            return ""
        slug = urlparse(board_url).path.strip("/").split("/")[0]
        soup = BeautifulSoup(resp.text, "lxml")
        for a in soup.find_all("a", href=True):
            href = a["href"]
            if re.search(rf"lever\.co/{re.escape(slug)}/[0-9a-f-]{{36}}", href):
                logger.info(f"[Stage 3][Lever] {href}")
                return href
    except Exception as exc:
        logger.warning(f"[Stage 3][Lever] {exc}")
    return ""


async def _pos_ashby(board_url, client, timeout):
    """Get first job from Ashby board via GraphQL API."""
    try:
        slug = urlparse(board_url).path.strip("/").split("/")[0]
        r = await client.post(
            "https://jobs.ashbyhq.com/api/non-user-graphql",
            json={
                "operationName": "ApiJobBoardWithTeams",
                "variables": {"organizationHostedJobsPageName": slug},
                "query": """query ApiJobBoardWithTeams($organizationHostedJobsPageName: String!) {
                    jobBoard: jobBoardWithTeams(organizationHostedJobsPageName: $organizationHostedJobsPageName) {
                        jobPostings { id title jobUrl }
                    }
                }"""
            },
            headers={"Content-Type": "application/json"},
            timeout=timeout,
        )
        jobs = r.json().get("data", {}).get("jobBoard", {}).get("jobPostings", [])
        if jobs:
            url = jobs[0].get("jobUrl", "")
            logger.info(f"[Stage 3][Ashby] {url}")
            return url
    except Exception as exc:
        logger.warning(f"[Stage 3][Ashby] {exc}")
    return ""


# ─────────────────────────────────────────────────────────────────────────────
# Orchestrator
# ─────────────────────────────────────────────────────────────────────────────

STAGE_TIMEOUTS = {1: 20.0, 2: 25.0, 3: 25.0}


async def run_pipeline(url: str) -> JobSourceResult:
    result = JobSourceResult()
    async with httpx.AsyncClient(
        follow_redirects=True,
        headers=DEFAULT_HEADERS,
        timeout=30.0,
    ) as client:

        # Stage 1
        try:
            name, website = await asyncio.wait_for(
                crawl_job_listing(url, client),
                timeout=STAGE_TIMEOUTS[1],
            )
            result.company_name    = name
            result.company_website = website
            result.stage_reached   = 1
        except asyncio.TimeoutError:
            result.status = "partial"; return result
        except Exception as exc:
            result.status = "failed"
            result.error  = str(exc)
            return result

        if not result.company_website:
            result.status = "partial"; return result

        # Stage 2
        try:
            career_url = await asyncio.wait_for(
                find_career_page(result.company_website, client),
                timeout=STAGE_TIMEOUTS[2],
            )
            result.career_page_url = career_url
            result.stage_reached   = 2
        except Exception as exc:
            logger.error(f"[Stage 2] {exc}")
            result.status = "partial"; return result

        # Stage 3
        try:
            position_url = await asyncio.wait_for(
                extract_open_position(result.career_page_url, client,
                                      original_url=url),
                timeout=STAGE_TIMEOUTS[3],
            )
            result.open_position_url = position_url
            result.stage_reached     = 3
            result.status            = "complete"
        except Exception as exc:
            logger.error(f"[Stage 3] {exc}")
            result.status = "partial"

    return result


async def run_batch(urls: list[str], max_concurrency: int = 5) -> list[JobSourceResult]:
    sem = asyncio.Semaphore(max_concurrency)
    async def _guarded(url):
        async with sem:
            return await run_pipeline(url)
    return await asyncio.gather(*[_guarded(u) for u in urls])


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s [%(levelname)s] %(message)s")

    urls = sys.argv[1:] or [
        "https://boards.greenhouse.io/reddit",
        "https://boards.greenhouse.io/airbnb",
        "https://job-boards.greenhouse.io/intercom",
        "https://job-boards.greenhouse.io/twilio",
        "https://boards.greenhouse.io/figma",
    ]

    results = asyncio.run(run_batch(urls))

    print("\n=== JOBNOVA Part 2 – Results ===")
    print(f"{'company_name':<12}  {'career_page_url':<45}  open_position_url")
    print("─" * 120)
    for r in results:
        if r.status == "complete":
            print(r.to_csv_row())
        else:
            print(f"[{r.status.upper()}] {r.company_name or '?'} "
                  f"stage={r.stage_reached} error={r.error}")

    print("\n=== JSON ===")
    print(json.dumps([r.to_dict() for r in results], indent=2))