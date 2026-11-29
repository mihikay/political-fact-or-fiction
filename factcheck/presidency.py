"""Fetch a transcript from the American Presidency Project (UC Santa Barbara)."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import requests
from bs4 import BeautifulSoup

CACHE = Path(__file__).resolve().parent.parent / "data" / "cache" / "speeches"


@dataclass
class Speech:
    title: str
    speaker: str
    date: str  # YYYY-MM-DD
    text: str
    url: str


def fetch(url: str) -> Speech:
    if not url.startswith("https://www.presidency.ucsb.edu/documents/"):
        raise ValueError("Expected a https://www.presidency.ucsb.edu/documents/... link")
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / (hashlib.sha1(url.encode()).hexdigest()[:16] + ".html")
    if not path.exists():
        r = requests.get(url, timeout=30, headers={"User-Agent": "political-fact-or-fiction (research project)"})
        r.raise_for_status()
        path.write_text(r.text)
    soup = BeautifulSoup(path.read_text(), "html.parser")
    body = soup.select_one(".field-docs-content")
    if body is None:
        raise ValueError("Could not find the transcript on that page")
    paras = [p.get_text(" ", strip=True) for p in body.find_all("p")]
    date = datetime.strptime(soup.select_one(".date-display-single").get_text(strip=True), "%B %d, %Y")
    return Speech(
        title=soup.select_one("h1").get_text(strip=True),
        speaker=soup.select_one(".diet-title a").get_text(strip=True),
        date=date.strftime("%Y-%m-%d"),
        text="\n".join(p for p in paras if p),
        url=url,
    )
