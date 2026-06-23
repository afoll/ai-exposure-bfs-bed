"""Phase 3 — Webb (2020) occupation exposure (user-fetched 2026-05-18).

Source: data/raw/webb/exposure_by_occ1990dd_lswt2010.xls (despite the .xls
name the file is CSV — confirmed by content). Columns per Webb's codebook:
occ1990dd, occ1990dd_title, lswt2010 (ACS-2010 FTE labor-supply weight),
pct_software, pct_robot, pct_ai (0–100 exposure-score percentiles).

Standardized here at the occupation (occ1990dd) level. The occ1990dd→SOC
bridge needed to roll Webb up to NAICS via OEWS is the OPEN crosswalk-vintage
user check-in (occ1990dd↔occ2010↔SOC) — deliberately not fabricated here.
"""

from __future__ import annotations

import pathlib

import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
SRC = ROOT / "data" / "raw" / "webb" / "exposure_by_occ1990dd_lswt2010.xls"
PROC = ROOT / "data" / "processed"


def _z(s: pd.Series) -> pd.Series:
    return (s - s.mean()) / s.std(ddof=0)


def main() -> None:
    w = pd.read_csv(SRC)  # CSV content, .xls extension
    w["occ1990dd"] = w.occ1990dd.astype(str).str.strip()
    for c in ["pct_ai", "pct_software", "pct_robot"]:
        w[c + "_z"] = _z(w[c])
    w.to_parquet(PROC / "exposure_webb_occ1990dd.parquet", index=False)
    print(f"  exposure_webb_occ1990dd: {w.shape} "
          f"occs={w.occ1990dd.nunique()} "
          f"| pct_ai z mean={w.pct_ai_z.mean():.2g} sd={w.pct_ai_z.std(ddof=0):.3g}")
    top = w.nlargest(5, "pct_ai")[["occ1990dd_title", "pct_ai"]]
    print("  highest AI exposure (face check):",
          ", ".join(f"{t} ({p:.0f})" for t, p in top.itertuples(index=False)))


if __name__ == "__main__":
    print("Building Webb occupation exposure:")
    main()
    print("Done -> data/processed/  (occ1990dd->SOC roll-up = open check-in)")
