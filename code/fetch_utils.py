"""Shared download helpers for Phase 2 data collection.

Provenance discipline (per PROJECT_BRIEF): every raw download is written under
data/raw/<source>/ and recorded with its source URL + retrieval date. Existing
files are never silently overwritten — a revised series is versioned by suffix.
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import pathlib

import requests

RAW = pathlib.Path(__file__).resolve().parents[1] / "data" / "raw"
UA = {"User-Agent": "Mozilla/5.0 (academic research; agi-entrepreneurship)"}


def _sha256(p: pathlib.Path) -> str:
    h = hashlib.sha256()
    h.update(p.read_bytes())
    return h.hexdigest()[:16]


def fetch(url: str, source: str, filename: str, *, timeout: int = 120) -> pathlib.Path:
    """Download url into data/raw/<source>/<filename>.

    Never overwrites: if the target exists with identical bytes it is kept; if it
    exists with different bytes the new copy is saved as <stem>__rev<YYYYMMDD><ext>
    so revised vintages are preserved side by side.
    """
    dest_dir = RAW / source
    dest_dir.mkdir(parents=True, exist_ok=True)
    target = dest_dir / filename

    r = requests.get(url, headers=UA, timeout=timeout)
    r.raise_for_status()
    data = r.content

    if target.exists():
        new_h = hashlib.sha256(data).hexdigest()
        if new_h == hashlib.sha256(target.read_bytes()).hexdigest():
            print(f"  = unchanged: {source}/{filename}")
            return target
        stamp = _dt.date.today().strftime("%Y%m%d")
        target = dest_dir / f"{target.stem}__rev{stamp}{target.suffix}"

    target.write_bytes(data)
    print(f"  + {source}/{target.name}  ({len(data):,} B, sha {_sha256(target)})")
    return target


def log_line(source: str, url: str, note: str = "") -> str:
    """One provenance row for the per-source README."""
    today = _dt.date.today().isoformat()
    return f"| {url} | {today} | {note} |"
