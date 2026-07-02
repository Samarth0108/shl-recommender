"""
Scrapes the live SHL product catalog (Individual Test Solutions only) into the
same schema used by data/catalog.json.

NOT runnable in the sandbox this project was built in (shl.com is not on the
network allowlist there). Run this on a machine/CI job with normal internet
access, then commit the regenerated data/catalog.json.

    pip install requests beautifulsoup4
    python data/scrape_catalog.py --out data/catalog.json

The SHL catalog page paginates via ?start=N and separates "Individual Test
Solutions" (type=1) from "Pre-packaged Job Solutions" (type=2) with a
`type` query parameter and a two-column key (Remote Testing / Adaptive & IRT)
plus a "Test Type" letter legend (A/B/C/D/E/K/P/S) shown as badges per row.
"""
from __future__ import annotations
import argparse
import json
import re
import time
from typing import List, Dict, Optional
from urllib.parse import urljoin

import requests
from bs4 import BeautifulSoup

BASE = "https://www.shl.com"
CATALOG_URL = BASE + "/solutions/products/product-catalog/"
HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; SHLCatalogBot/1.0)"}

TEST_TYPE_LABELS = {
    "A": "Ability & Aptitude", "B": "Biodata & Situational Judgement", "C": "Competencies",
    "D": "Development & 360", "E": "Assessment Exercises", "K": "Knowledge & Skills",
    "P": "Personality & Behavior", "S": "Simulations",
}


def fetch(url: str) -> BeautifulSoup:
    resp = requests.get(url, headers=HEADERS, timeout=20)
    resp.raise_for_status()
    return BeautifulSoup(resp.text, "html.parser")


def list_individual_test_solution_links(max_pages: int = 40) -> List[str]:
    """Walks the paginated 'Individual Test Solutions' listing (type=1) and
    collects every assessment detail-page URL."""
    links: List[str] = []
    start = 0
    page_size = 12  # SHL's catalog table page size at time of writing
    for _ in range(max_pages):
        url = f"{CATALOG_URL}?start={start}&type=1"
        soup = fetch(url)
        rows = soup.select("table tr") or soup.select(".product-catalogue__row")
        found_this_page = 0
        for row in rows:
            a = row.find("a", href=True)
            if a and "/product-catalog/view/" in a["href"]:
                links.append(urljoin(BASE, a["href"]))
                found_this_page += 1
        if found_this_page == 0:
            break
        start += page_size
        time.sleep(0.5)  # be polite
    # de-duplicate, preserve order
    seen = set()
    ordered = []
    for l in links:
        if l not in seen:
            seen.add(l)
            ordered.append(l)
    return ordered


def parse_detail_page(url: str) -> Optional[Dict]:
    soup = fetch(url)
    name_el = soup.find("h1")
    name = name_el.get_text(strip=True) if name_el else None
    if not name:
        return None

    desc_el = soup.find("meta", attrs={"name": "description"})
    description = desc_el["content"].strip() if desc_el and desc_el.get("content") else ""

    text = soup.get_text(" ", strip=True)

    # Test type badges are typically rendered as single-letter labels near the title.
    type_match = re.findall(r"\b([ABCDEKPS])\b\s*=", text)
    test_type = type_match[0] if type_match else "K"

    remote = bool(re.search(r"Remote Testing[:\s]*Yes", text, re.I))
    adaptive = bool(re.search(r"Adaptive/?IRT[:\s]*Yes", text, re.I))

    dur_match = re.search(r"(\d+)\s*minutes", text, re.I)
    duration = int(dur_match.group(1)) if dur_match else 0

    levels = []
    for lvl in ["Entry-Level", "Graduate", "Mid-Professional", "Professional Individual Contributor",
                "Supervisor", "Manager", "Director"]:
        if lvl.lower() in text.lower():
            levels.append(lvl)

    slug = url.rstrip("/").split("/")[-1]
    return {
        "id": slug,
        "name": name,
        "url": url,
        "test_type": test_type,
        "test_type_label": TEST_TYPE_LABELS.get(test_type, "Knowledge & Skills"),
        "description": description or name,
        "job_levels": levels,
        "duration_minutes": duration,
        "remote_testing": remote,
        "adaptive_irt": adaptive,
        "keywords": [],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="data/catalog.json")
    args = parser.parse_args()

    links = list_individual_test_solution_links()
    print(f"Found {len(links)} individual test solution pages")

    items = []
    for i, link in enumerate(links):
        try:
            item = parse_detail_page(link)
            if item:
                items.append(item)
        except Exception as exc:  # noqa: BLE001
            print(f"  skip {link}: {exc}")
        time.sleep(0.3)
        if (i + 1) % 10 == 0:
            print(f"  ...{i + 1}/{len(links)}")

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(items, f, indent=2)
    print(f"Wrote {len(items)} items to {args.out}")


if __name__ == "__main__":
    main()
