"""a16z (Andreessen Horowitz) data source — extracts embedded JSON from portfolio page."""

import json
import re

import httpx

PORTFOLIO_URL = "https://a16z.com/portfolio/"


def _slugify(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")


def fetch() -> list[dict]:
    print(f"[a16z] Fetching {PORTFOLIO_URL} ...")
    resp = httpx.get(PORTFOLIO_URL, timeout=30, follow_redirects=True)
    resp.raise_for_status()

    match = re.search(
        r"window\.a16z_portfolio_companies\s*=\s*(\[.*?\]);",
        resp.text,
        re.DOTALL,
    )
    if not match:
        raise RuntimeError("Could not find embedded portfolio JSON on a16z.com")

    raw = json.loads(match.group(1))
    print(f"[a16z] Found {len(raw)} companies in embedded JSON")

    companies = []
    for c in raw:
        name = c.get("title", "").strip()
        if not name:
            continue

        description = c.get("overview") or ""
        announcement = c.get("announcement")
        if announcement and announcement.get("excerpt"):
            if not description:
                description = announcement["excerpt"]
            elif len(announcement["excerpt"]) > len(description):
                description = announcement["excerpt"]

        stages = c.get("stages") or []
        stage_str = ", ".join(stages) if stages else None

        founders_raw = c.get("founders") or ""
        founders = [f.strip() for f in founders_raw.split(",") if f.strip()] if founders_raw else []

        companies.append({
            "name": name,
            "slug": _slugify(name),
            "source": "a16z",
            "one_liner": description[:120] + "..." if len(description) > 120 else description or None,
            "long_description": description or None,
            "website": c.get("web") or None,
            "logo_url": c.get("logo") or None,
            "tags": [],
            "industries": [],
            "batch": c.get("year_founded") or None,
            "status": _derive_status(c),
            "stage": stage_str,
            "team_size": None,
            "location": None,
            "source_url": (announcement or {}).get("permalink"),
            "founders": founders,
        })

    print(f"[a16z] {len(companies)} companies normalized")
    return companies


def _derive_status(c: dict) -> str | None:
    ticker = c.get("ticker_symbol")
    if ticker:
        return "Public"
    acquirer = c.get("acquirer")
    if acquirer:
        return "Acquired"
    if c.get("exit_date"):
        return "Exited"
    return "Active"
