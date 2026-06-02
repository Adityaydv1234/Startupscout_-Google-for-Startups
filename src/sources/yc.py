"""Y Combinator data source — fetches from the yc-oss public JSON API."""

import httpx

API_URL = "https://yc-oss.github.io/api/companies/all.json"


def fetch() -> list[dict]:
    print(f"[YC] Fetching from {API_URL} ...")
    resp = httpx.get(API_URL, timeout=30)
    resp.raise_for_status()
    raw = resp.json()

    companies = []
    for c in raw:
        companies.append({
            "name": c.get("name", ""),
            "slug": c.get("slug", ""),
            "source": "yc",
            "one_liner": c.get("one_liner"),
            "long_description": c.get("long_description"),
            "website": c.get("website"),
            "logo_url": c.get("small_logo_thumb_url"),
            "tags": c.get("tags") or [],
            "industries": c.get("industries") or [],
            "batch": c.get("batch"),
            "status": c.get("status"),
            "stage": c.get("stage"),
            "team_size": c.get("team_size"),
            "location": c.get("all_locations"),
            "source_url": c.get("url"),
            "founders": [],
        })

    print(f"[YC] {len(companies)} companies fetched")
    return companies
