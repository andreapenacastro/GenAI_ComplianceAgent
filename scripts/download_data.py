"""Download the EUR-Lex source texts into data/raw/.

Sources: EU AI Act (consolidated 2026-07-27 and original 2024), Regulation (EU)
2026/1744 (Digital Omnibus on AI), and the GDPR. The texts are the official EU
legal acts published on EUR-Lex; their content may be reused free of charge with
attribution. They are downloaded from the Publications Office (Cellar) address of
each act, because eur-lex.europa.eu blocks scripted requests.

Usage:
    uv run python scripts/download_data.py

Output:
    data/raw/*.html        the downloaded pages (git-ignored)
    data/raw/SOURCES.json  URL, HTTP status, size, timestamp and SHA-256 per file
"""

import datetime as dt
import hashlib
import json
from pathlib import Path

import requests

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"

# File name -> CELEX number of the act
CELEX = {
    "aia_consolidated_2026-07-27.html": "02024R1689-20260727",
    "aia_original_2024.html": "32024R1689",
    "omnibus_2026-1744.html": "32026R1744",
    "gdpr_2016-679.html": "32016R0679",
}

CELLAR_URL = "https://publications.europa.eu/resource/celex/{celex}"
EURLEX_URL = "https://eur-lex.europa.eu/legal-content/EN/TXT/?uri=CELEX:{celex}"

HEADERS = {
    "User-Agent": "GenAI-ComplianceAgent course project (Albert School)",
    "Accept": "application/xhtml+xml, text/html;q=0.9",
    "Accept-Language": "eng",
}


def main() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    manifest = {}
    for name, celex in CELEX.items():
        url = CELLAR_URL.format(celex=celex)
        print(f"Downloading {name} ...")
        try:
            resp = requests.get(url, headers=HEADERS, timeout=120, allow_redirects=True)
        except requests.RequestException as exc:
            print(f"  FAILED: {exc}")
            continue
        print(f"  HTTP {resp.status_code}, {len(resp.content)} bytes, "
              f"content-type: {resp.headers.get('Content-Type')}")
        if resp.status_code != 200 or not resp.content:
            print(f"  NOT SAVED. TODO: check {url} in a browser, or save it by hand as {RAW / name}")
            continue
        if len(resp.content) < 50_000:
            print("  WARNING: file is small, probably not the full text. TODO: check it.")
        (RAW / name).write_bytes(resp.content)
        manifest[name] = {
            "celex": celex,
            "url": url,
            "eurlex_url": EURLEX_URL.format(celex=celex),
            "final_url": resp.url,
            "content_type": resp.headers.get("Content-Type"),
            "http_status": resp.status_code,
            "bytes": len(resp.content),
            "downloaded_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
            "sha256": hashlib.sha256(resp.content).hexdigest(),
        }

    (RAW / "SOURCES.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\nWrote {RAW / 'SOURCES.json'} ({len(manifest)} of {len(CELEX)} files saved)")


if __name__ == "__main__":
    main()