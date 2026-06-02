"""South Park Commons data source — extracts embedded JSON from companies page."""

import json

import httpx
from bs4 import BeautifulSoup

COMPANIES_URL = "https://www.southparkcommons.com/companies"


def fetch() -> list[dict]:
    print(f"[SPC] Fetching {COMPANIES_URL} ...")
    resp = httpx.get(COMPANIES_URL, timeout=30, follow_redirects=True)
    resp.raise_for_status()

    soup = BeautifulSoup(resp.text, "lxml")
    script = soup.find("script", id="company-data")
    if not script or not script.string:
        raise RuntimeError("Could not find #company-data script tag on SPC page")

    raw = json.loads(script.string)
    print(f"[SPC] Found {len(raw)} companies in embedded JSON")

    companies = []
    for c in raw:
        name = c.get("name", "").strip()
        if not name:
            continue

        bio = (c.get("bio") or "").strip()
        industry = c.get("industry") or ""

        companies.append({
            "name": name,
            "slug": c.get("slug", ""),
            "source": "spc",
            "one_liner": bio[:120] + "..." if len(bio) > 120 else bio or None,
            "long_description": bio or None,
            "website": None,
            "logo_url": f"https://www.southparkcommons.com{c['thumbnailUrl']}" if c.get("thumbnailUrl") else None,
            "tags": [],
            "industries": [industry] if industry else [],
            "batch": c.get("founded"),
            "status": c.get("status") or "Active",
            "stage": None,
            "team_size": None,
            "location": c.get("location"),
            "source_url": f"https://www.southparkcommons.com/companies/{c.get('slug', '')}",
            "founders": [],
        })

    print(f"[SPC] {len(companies)} companies normalized")
    return companies
