"""Download the two raw ECN result files into data/raw/ and check their MD5s.

    python scripts/download_data.py            (skips files that already exist)
    python scripts/download_data.py --force    (downloads again)

The raw files hold candidates' family names and addresses, so they are git-ignored
and fetched from the Election Commission instead of being committed.
"""
import argparse
import hashlib
import sys
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
HOME = "https://result.election.gov.np/"
HANDLER = HOME + "Handlers/SecureJson.ashx?file=JSONFiles/ElectionResultCentral{year}.txt"

# Hashes of the copies used in the report (accessed 2026-11-26). See data/README.md.
EXPECTED_MD5 = {
    "2079": "27dcfdfaeb659370620ed5e2ce3780da",
    "2082": "3de928194086fdf1b04397e1d46013fa",
}


def download(year, session, token):
    resp = session.get(
        HANDLER.format(year=year),
        headers={"X-CSRF-Token": token, "Referer": HOME, "X-Requested-With": "XMLHttpRequest"},
        timeout=120,
    )
    resp.raise_for_status()
    if not resp.content.lstrip().startswith(b"["):
        raise RuntimeError(f"{year}: ECN did not send JSON (got {resp.content[:80]!r})")
    return resp.content


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true", help="download even if the file exists")
    args = parser.parse_args()
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    session = requests.Session()
    session.headers["User-Agent"] = "Mozilla/5.0 (course project data download)"
    # Loading the home page sets the session and CsrfToken cookies the handler checks.
    session.get(HOME, timeout=60).raise_for_status()
    token = session.cookies.get("CsrfToken")
    if not token:
        sys.exit("No CsrfToken cookie from result.election.gov.np, the site may have changed.")

    all_match = True
    for year, md5 in EXPECTED_MD5.items():
        out = RAW_DIR / f"ecn_{year}_fptp_candidates.json"
        if out.exists() and not args.force:
            print(f"{year}: {out.name} already there, skipping (use --force to download again)")
            body = out.read_bytes()
        else:
            body = download(year, session, token)
            out.write_bytes(body)
            print(f"{year}: saved {len(body) / 1e6:.1f} MB to {out.relative_to(ROOT)}")
        got = hashlib.md5(body).hexdigest()
        if got == md5:
            print(f"{year}: MD5 {got} matches data/README.md")
        else:
            all_match = False
            print(f"{year}: MD5 {got} does NOT match {md5}. ECN may have updated the file, "
                  "so results can differ a little from the report.")
    return 0 if all_match else 1


if __name__ == "__main__":
    sys.exit(main())
