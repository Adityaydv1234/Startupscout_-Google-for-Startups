"""Sequoia Capital data source — WP REST API for slugs, detail pages for descriptions."""

import time

import httpx
from bs4 import BeautifulSoup

WP_API = "https://sequoiacap.com/wp-json/wp/v2/company"
DETAIL_BASE = "https://sequoiacap.com/companies"
PER_PAGE = 100
REQUEST_DELAY = 0.3


def _fetch_all_slugs(client: httpx.Client) -> list[dict]:
    """Get all company slugs and titles via the WP REST API."""
    page = 1
    all_items = []
    while True:
        resp = client.get(WP_API, params={"per_page": PER_PAGE, "page": page})
        if resp.status_code == 400:
            break
        resp.raise_for_status()
        items = resp.json()
        if not items:
            break
        all_items.extend(items)
        total = int(resp.headers.get("x-wp-total", 0))
        print(f"[Sequoia]   API page {page}: {len(items)} items (total: {total})")
        if len(all_items) >= total:
            break
        page += 1
    return all_items


def _scrape_detail(client: httpx.Client, slug: str) -> dict | None:
    """Scrape a single company detail page for description and metadata."""
    url = f"{DETAIL_BASE}/{slug}/"
    try:
        resp = client.get(url)
        if resp.status_code != 200:
            return None
    except httpx.HTTPError:
        return None

    soup = BeautifulSoup(resp.text, "lxml")

    description = ""
    desc_el = soup.find("div", class_="l-two-col__col")
    if desc_el:
        description = desc_el.get_text(strip=True)

    milestones = {}
    team_members = []
    for clist in soup.find_all("div", class_="clist"):
        header_el = clist.find(class_="clist__heading")
        if not header_el:
            continue
        heading = header_el.get_text(strip=True).lower()
        items = [li.get_text(strip=True) for li in clist.find_all(class_="clist__item")]
        if "milestone" in heading:
            for item in items:
                if item.startswith("Founded"):
                    milestones["founded"] = item.replace("Founded", "").strip()
                elif item.startswith("Partnered"):
                    milestones["partnered"] = item.replace("Partnered", "").strip()
        elif "team" in heading:
            team_members = items

    categories = []
    for link in soup.find_all("a", class_="c-post-tag"):
        categories.append(link.get_text(strip=True))

    logo_el = soup.find("img", class_=lambda c: c and "logo" in c if c else False)
    logo_url = logo_el["src"] if logo_el and logo_el.get("src") else None

    return {
        "description": description,
        "founded": milestones.get("founded"),
        "partnered": milestones.get("partnered"),
        "founders": team_members,
        "categories": categories,
        "logo_url": logo_url,
    }


def fetch() -> list[dict]:
    print("[Sequoia] Fetching company list via WP API ...")
    client = httpx.Client(timeout=15, follow_redirects=True)

    try:
        wp_items = _fetch_all_slugs(client)
        print(f"[Sequoia] {len(wp_items)} companies found via API")

        companies = []
        total = len(wp_items)
        for i, item in enumerate(wp_items):
            slug = item.get("slug", "")
            title = item.get("title", {}).get("rendered", "")
            if not slug or not title:
                continue

            if (i + 1) % 50 == 0 or i == 0:
                print(f"[Sequoia]   Scraping detail pages: {i + 1}/{total} ...")

            detail = _scrape_detail(client, slug)
            time.sleep(REQUEST_DELAY)

            if not detail:
                companies.append(_make_company(title, slug, "", None, None, [], [], None))
                continue

            companies.append(_make_company(
                title, slug,
                detail["description"],
                detail["founded"],
                detail["partnered"],
                detail["founders"],
                detail["categories"],
                detail["logo_url"],
            ))

        print(f"[Sequoia] {len(companies)} companies normalized")
        return companies
    finally:
        client.close()


def _make_company(
    name: str, slug: str, description: str,
    founded: str | None, partnered: str | None,
    founders: list[str], categories: list[str],
    logo_url: str | None,
) -> dict:
    return {
        "name": name,
        "slug": slug,
        "source": "sequoia",
        "one_liner": description[:120] + "..." if len(description) > 120 else description or None,
        "long_description": description or None,
        "website": None,
        "logo_url": logo_url,
        "tags": [],
        "industries": categories,
        "batch": partnered or founded,
        "status": None,
        "stage": None,
        "team_size": None,
        "location": None,
        "source_url": f"https://sequoiacap.com/companies/{slug}/",
        "founders": founders,
    }
