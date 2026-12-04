"""Fetch official pages, extract the main text, and chunk it.

Usage (from the repo root):
    python -m rag.ingest                       # visa / post-study-work sources
    python -m rag.ingest --programs data/programs.csv   # + program pages from Person 1

Writes rag/store/docs.jsonl and rag/store/chunks.jsonl.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import requests
import yaml

from . import config
from .chunking import chunk_document

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/124.0 Safari/537.36 AdmitWise-student-project"
    ),
    "Accept-Language": "en-US,en;q=0.9",
}


def load_sources(path: Path = config.SOURCES_FILE) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f) or []


def load_program_sources(csv_path: Path) -> list[dict]:
    """Program pages from Person 1's table (needs program_id, university, program_name, country, url)."""
    out = []
    with open(csv_path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            url = (row.get("url") or "").strip()
            if not url:
                continue
            out.append(
                {
                    "country": row.get("country", ""),
                    "topic": "program",
                    "program_id": row.get("program_id", ""),
                    "title": f"{row.get('university', '')} - {row.get('program_name', '')}".strip(" -"),
                    "url": url,
                }
            )
    return out


# Some sites don't answer scripted downloads (canada.ca) or only render with JavaScript
# (make-it-in-germany.com, homeaffairs.gov.au). For those, open the page in your browser,
# press Ctrl+S, choose "Webpage, Complete" and save it into rag/saved_pages/.
# Ingest matches each saved file to its source URL and uses it instead of downloading.
SAVED_PAGES_DIR = config.RAG_DIR / "saved_pages"


def _norm_url(u: str) -> str:
    u = u.strip().lower().split("#", 1)[0].split("?", 1)[0]
    return u.split("://", 1)[-1].removeprefix("www.").rstrip("/")


def load_saved_pages(folder: Path | None = None) -> dict[str, Path]:
    """Map normalised URL -> saved HTML file, using the page's canonical link, og:url or 'saved from' marker."""
    import re

    folder = folder or SAVED_PAGES_DIR
    found: dict[str, Path] = {}
    if not folder.exists():
        return found
    patterns = [
        r'<link[^>]+rel=["\']canonical["\'][^>]+href=["\']([^"\']+)',
        r'<link[^>]+href=["\']([^"\']+)["\'][^>]+rel=["\']canonical',
        r'<meta[^>]+property=["\']og:url["\'][^>]+content=["\']([^"\']+)',
        r"saved from url=\(\d+\)(\S+)",
    ]
    for f in sorted(folder.glob("*.htm*")):
        head = f.read_text(encoding="utf-8", errors="ignore")[:300_000]
        for pat in patterns:
            for u in re.findall(pat, head, re.I):
                found.setdefault(_norm_url(u), f)
    return found


def fetch(url: str, retries: int = 1, timeout: int = 12) -> str:
    last = None
    for attempt in range(retries + 1):
        try:
            r = requests.get(url, headers=HEADERS, timeout=timeout)
            r.raise_for_status()
            return r.text
        except requests.RequestException as e:  # noqa: PERF203
            last = e
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"fetch failed: {last}")


def extract_text(html: str, url: str) -> tuple[str, str]:
    """Return (title, markdown-ish text). trafilatura first, BeautifulSoup fallback."""
    title = ""
    text = ""
    try:
        import trafilatura

        text = trafilatura.extract(
            html,
            url=url,
            output_format="markdown",
            include_tables=True,
            include_links=False,
            favor_recall=True,
        ) or ""
        meta = trafilatura.extract_metadata(html)
        if meta and meta.title:
            title = meta.title
    except Exception:  # pragma: no cover - fallback path
        text = ""
    if len(text) < 300:
        from bs4 import BeautifulSoup

        soup = BeautifulSoup(html, "html.parser")
        for tag in soup(["script", "style", "nav", "header", "footer", "aside", "form"]):
            tag.decompose()
        main = soup.find("main") or soup.find("article") or soup.body or soup
        lines = []
        for el in main.find_all(["h1", "h2", "h3", "h4", "p", "li", "td"]):
            t = el.get_text(" ", strip=True)
            if not t:
                continue
            if el.name in {"h1", "h2", "h3", "h4"}:
                lines.append("#" * int(el.name[1]) + " " + t)
            elif el.name == "li":
                lines.append("- " + t)
            else:
                lines.append(t)
        bs_text = "\n\n".join(lines)
        if len(bs_text) > len(text):
            text = bs_text
        if not title and soup.title:
            title = soup.title.get_text(strip=True)
    return title, text


def doc_id_for(url: str) -> str:
    return hashlib.sha1(url.encode()).hexdigest()[:12]


def ingest(sources: list[dict], min_chars: int = 800) -> tuple[list[dict], list[dict]]:
    from urllib.parse import urlparse

    docs, failures = [], []
    saved = load_saved_pages()
    if saved:
        print(f"Found {len(saved)} saved page(s) in {SAVED_PAGES_DIR}")
    unresponsive: set[str] = set()  # hosts that timed out once: don't wait on them again
    for i, src in enumerate(sources, 1):
        url = src["url"]
        host = urlparse(url).netloc
        print(f"[{i}/{len(sources)}] {url}")
        try:
            if (f := saved.get(_norm_url(url))) is not None:
                html = f.read_text(encoding="utf-8", errors="ignore")
                print(f"    using saved page: {f.name}")
            elif host in unresponsive:
                raise RuntimeError(f"{host} did not respond earlier; save this page into rag/saved_pages/")
            else:
                html = fetch(url)
            page_title, text = extract_text(html, url)
        except Exception as e:
            msg = str(e)
            if "timed out" in msg.lower() or "timeout" in msg.lower():
                unresponsive.add(host)
            print(f"    ! skipped: {msg[:160]}")
            failures.append({"url": url, "error": msg})
            continue
        if len(text) < min_chars:
            print(f"    ! skipped: only {len(text)} chars extracted (page needs JavaScript: save it from your browser)")
            failures.append({"url": url, "error": f"too little text ({len(text)} chars)"})
            continue
        doc = {
            "doc_id": doc_id_for(url),
            "url": url,
            "title": src.get("title") or page_title or url,
            "country": src.get("country", ""),
            "topic": src.get("topic", ""),
            "program_id": src.get("program_id", ""),
            "fetched_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "text": text,
        }
        docs.append(doc)
        print(f"    ok: {len(text):,} chars")
        time.sleep(0.5)  # be polite to government sites
    return docs, failures


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Fetch and chunk AdmitWise sources")
    ap.add_argument("--programs", type=Path, default=None, help="Person 1's programs.csv (optional)")
    ap.add_argument("--no-visa", action="store_true", help="skip the visa sources in sources.yaml")
    args = ap.parse_args(argv)

    sources = [] if args.no_visa else load_sources()
    programs_csv = args.programs or (config.PROGRAMS_CSV if config.PROGRAMS_CSV.exists() else None)
    if programs_csv:
        prog = load_program_sources(programs_csv)
        print(f"Adding {len(prog)} program pages from {programs_csv}")
        sources += prog
    if not sources:
        print("No sources to ingest.")
        return 1

    docs, failures = ingest(sources)
    config.STORE_DIR.mkdir(parents=True, exist_ok=True)
    with open(config.DOCS_FILE, "w", encoding="utf-8") as f:
        for d in docs:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")

    chunks = [c.to_dict() for d in docs for c in chunk_document(d)]
    with open(config.CHUNKS_FILE, "w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")

    with open(config.STORE_DIR / "ingest_report.json", "w", encoding="utf-8") as f:
        json.dump({"docs": len(docs), "chunks": len(chunks), "failures": failures}, f, indent=2)

    print(f"\nDone: {len(docs)} docs, {len(chunks)} chunks, {len(failures)} failures.")
    if failures:
        print("Failed URLs are listed in rag/store/ingest_report.json.")
        print("To include a page that was skipped: open it in your browser, press Ctrl+S (Webpage, Complete),")
        print("save it into rag/saved_pages/ and run `python -m rag.ingest` again.")
    print("Next: python -m rag.index")
    return 0


if __name__ == "__main__":
    sys.exit(main())
