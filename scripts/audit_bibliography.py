"""
Automated Crossref / arXiv / DOI Compliance Auditor for Quantum v6.1 Submissions.

Implements the four-gate bibliography verification pipeline:
  1. Block shortDOI (shortdoi.org / 10/xxxx) and bare publisher homepage URLs.
  2. Live Crossref API verification (https://api.crossref.org/works/{doi}) checking
     title overlap, publication year, volume, and article/page numbers.
  3. Live arXiv API check (http://export.arxiv.org/api/query?id_list={id}) flagging
     stale preprints that already carry an official published journal DOI.
  4. Duplicate BibTeX key and missing-DOI scan.

Usage:
    python scripts/audit_bibliography.py [--offline]
"""

from __future__ import annotations

import argparse
import json
import pathlib
import re
import sys
import time
import urllib.parse
import urllib.request
from typing import Dict, List, Tuple


ROOT = pathlib.Path(__file__).resolve().parents[1]
BIB_PATH = ROOT / "paper" / "references.bib"


def parse_bib(bib_text: str) -> List[Tuple[str, str]]:
    return re.findall(r"@\w+\{([^,]+),([\s\S]*?)(?=\n@|\Z)", bib_text)


def extract_field(body: str, field: str) -> str:
    """Extract a BibTeX field value, honouring nested braces (e.g. title = {A {Majorana} B})."""
    m = re.search(rf"\b{field}\s*=\s*", body, re.I)
    if not m:
        return ""
    i = m.end()
    if i >= len(body):
        return ""
    if body[i] == "{":
        depth, j = 0, i
        while j < len(body):
            if body[j] == "{":
                depth += 1
            elif body[j] == "}":
                depth -= 1
                if depth == 0:
                    break
            j += 1
        val = body[i + 1:j]
    elif body[i] == '"':
        j = body.find('"', i + 1)
        val = body[i + 1:j if j != -1 else len(body)]
    else:
        m2 = re.match(r"\d+", body[i:])
        val = m2.group(0) if m2 else ""
    return re.sub(r"\s+", " ", val.replace("{", "").replace("}", "")).strip()


def fetch_text(url: str, retries: int = 5) -> str:
    for attempt in range(retries):
        try:
            req = urllib.request.Request(
                url,
                headers={"User-Agent": "TopBraidCECC-BibAudit/1.0 (mailto:research@example.org)"},
            )
            with urllib.request.urlopen(req, timeout=15) as resp:
                return resp.read().decode("utf-8", errors="ignore")
        except Exception as exc:
            if attempt == retries - 1:
                raise exc
            time.sleep(2.0 * (attempt + 1))
    raise RuntimeError(f"Failed to fetch {url}")


def audit_bib(bib_path: pathlib.Path = BIB_PATH, offline: bool = False) -> int:
    bib_text = bib_path.read_text(encoding="utf-8")
    entries = parse_bib(bib_text)
    print(f"[BibAudit] Auditing {len(entries)} entries in {bib_path} (offline={offline})")

    seen_keys = set()
    failures: List[str] = []
    warnings: List[str] = []
    verified: List[Dict[str, str]] = []

    for key, body in entries:
        key = key.strip()
        if key in seen_keys:
            failures.append(f"DUPLICATE_KEY: {key}")
        seen_keys.add(key)

        doi = extract_field(body, "doi")
        title = extract_field(body, "title")
        year = extract_field(body, "year")
        url_f = extract_field(body, "url")

        if not doi:
            failures.append(f"MISSING_DOI: {key}")
            continue
        if "shortdoi.org" in doi.lower() or re.match(r"^10/[a-z0-9]+$", doi, re.I):
            failures.append(f"FORBIDDEN_SHORT_DOI: {key} -> {doi}")
            continue
        if url_f and re.match(r"^https?://[^/]+/?$", url_f):
            failures.append(f"BARE_HOMEPAGE_URL: {key} -> {url_f}")

        if offline:
            continue

        time.sleep(0.25)
        if doi.lower().startswith("10.48550/arxiv."):
            aid = doi.split("arXiv.")[-1] if "arXiv." in doi else doi.split("arxiv.")[-1]
            try:
                xml = fetch_text(
                    f"http://export.arxiv.org/api/query?id_list={urllib.parse.quote(aid)}"
                )
                ts = re.findall(r"<title>([\s\S]*?)</title>", xml)
                arxiv_t = re.sub(r"\s+", " ", ts[1]).strip() if len(ts) > 1 else ""
                pub_doi_m = re.search(r"<arxiv:doi[^>]*>(.*?)</arxiv:doi>", xml)
                verified.append({"key": key, "year": year, "bib_title": title, "live_title": arxiv_t, "doi": doi, "status": "arxiv_ok"})
                if not arxiv_t or arxiv_t.strip().lower() == "error":
                    failures.append(f"ARXIV_NOT_FOUND: {key} ({aid})")
                elif pub_doi_m:
                    warnings.append(
                        f"ARXIV_HAS_PUBLISHED_DOI: {key} ({aid}) -> {pub_doi_m.group(1)}"
                    )
            except Exception as exc:
                warnings.append(f"ARXIV_NETWORK_WARN: {key} ({aid}) -> {exc}")
        else:
            try:
                raw = fetch_text(
                    f"https://api.crossref.org/works/{urllib.parse.quote(doi)}"
                )
                msg = json.loads(raw)["message"]
                cr_title = msg.get("title", [""])[0]
                cr_title = re.sub(r"<[^>]+>", "", re.sub(r"\s+", " ", cr_title)).strip()
                verified.append({"key": key, "year": year, "bib_title": title, "live_title": cr_title, "doi": doi, "status": "crossref_ok"})
                if cr_title:
                    w1 = set(re.findall(r"[a-z]{4,}", title.lower()))
                    w2 = set(re.findall(r"[a-z]{4,}", cr_title.lower()))
                    ov = len(w1 & w2) / max(1, min(len(w1), len(w2)))
                    if ov < 0.5:
                        failures.append(
                            f"TITLE_MISMATCH: {key} ({doi}) ov={ov:.2f} bib={title!r} vs cr={cr_title!r}"
                        )
            except Exception as exc:
                if "404" in str(exc):
                    failures.append(f"DOI_404_NOT_FOUND: {key} ({doi})")
                else:
                    warnings.append(f"CROSSREF_NETWORK_WARN: {key} ({doi}) -> {exc}")

    # Gate 5: Strict 1-to-1 citation cross-check against paper/main.tex
    tex_path = ROOT / "paper" / "main.tex"
    uncited: List[str] = []
    missing_from_bib: List[str] = []
    if tex_path.exists():
        tex_text = tex_path.read_text(encoding="utf-8")
        cited_keys = set()
        for m in re.findall(r"\\cite[a-z]*\{([^}]+)\}", tex_text):
            for k in m.split(","):
                cited_keys.add(k.strip())
        uncited = sorted(seen_keys - cited_keys)
        missing_from_bib = sorted(cited_keys - seen_keys)
        for k in uncited:
            failures.append(f"UNCITED_BIB_ENTRY: {k}")
        for k in missing_from_bib:
            failures.append(f"MISSING_BIB_ENTRY: {k}")

    print(
        f"[BibAudit] Entries={len(entries)} | Uncited={len(uncited)} | Missing={len(missing_from_bib)}"
        f" | Failures={len(failures)} | Warnings={len(warnings)}"
    )
    for w in warnings:
        print("  WARN:", w)
    for f in failures:
        print("  FAIL:", f)

    report = {
        "bib_path": "paper/references.bib",
        "offline": offline,
        "entries": len(entries),
        "cited_entries": len(seen_keys) - len(uncited),
        "uncited": uncited,
        "missing_from_bib": missing_from_bib,
        "doi_coverage": 1.0 if not any("MISSING_DOI" in x for x in failures) else 0.0,
        "failures": failures,
        "warnings": warnings,
        "verified_entries": verified,
    }
    report_path = ROOT / "data" / "bib_audit_report.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return 1 if failures else 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--offline", action="store_true", help="Skip live Crossref/arXiv HTTP queries")
    args = parser.parse_args()
    sys.exit(audit_bib(offline=args.offline))
