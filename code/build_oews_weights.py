"""Phase 3 — OEWS industry×occupation employment weights (user-fetched 2026-05-18).

Source: BLS OEWS national industry-specific files, vintages M2025 (latest) and
M2018 (brief's robustness check), in data/raw/oews/oesm{25,18}in4/.
We keep detailed-occupation rows (O_GROUP='detailed', 6-digit SOC) with
TOT_EMP, at NAICS sector (~NAICS-2) and 3-digit, OWN_CODE total (1235) where
present else all owners. Output: tidy (vintage, naics_level, naics, soc, emp).

These weights drive the occupation→industry roll-up of SOC-keyed exposure
measures (AIOE, Eloundou). Webb (occ1990dd) still needs the occ1990dd↔SOC
bridge — an open crosswalk-vintage user check-in, not done here.
"""

from __future__ import annotations

import pathlib

import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "oews"
PROC = ROOT / "data" / "processed"

FILES = {
    ("2025", "sector"): "oesm25in4/natsector_M2025_dl.xlsx",
    ("2025", "naics3"): "oesm25in4/nat3d_M2025_dl.xlsx",
    ("2018", "sector"): "oesm18in4/natsector_M2018_dl.xlsx",
    ("2018", "naics3"): "oesm18in4/nat3d_M2018_dl.xlsx",
}


def _load(vintage: str, level: str, relpath: str) -> pd.DataFrame:
    d = pd.read_excel(RAW / relpath)
    d.columns = [c.upper() for c in d.columns]
    # group column differs by vintage: 2025 'O_GROUP', 2018 'OCC_GROUP'
    grp = "O_GROUP" if "O_GROUP" in d.columns else "OCC_GROUP"
    d = d[d[grp].astype(str).str.lower() == "detailed"].copy()
    # OWN_CODE 1235 = "Total all ownerships" (2025 files only); keep it if used
    if "OWN_CODE" in d.columns and (d.OWN_CODE.astype(str) == "1235").any():
        d = d[d.OWN_CODE.astype(str) == "1235"]
    d["emp"] = pd.to_numeric(d.TOT_EMP, errors="coerce")  # '**'/'#' -> NaN
    d = d.dropna(subset=["emp"])
    out = pd.DataFrame({
        "vintage": vintage,
        "naics_level": level,
        "naics": d.NAICS.astype(str).str.strip(),
        "naics_title": d.NAICS_TITLE.astype(str).str.strip(),
        "soc": d.OCC_CODE.astype(str).str.strip(),
        "emp": d.emp,
    })
    return out


def main() -> None:
    parts = [_load(v, lv, fp) for (v, lv), fp in FILES.items()]
    all_ = pd.concat(parts, ignore_index=True)
    all_.to_parquet(PROC / "oews_emp_industry_occ.parquet", index=False)
    g = all_.groupby(["vintage", "naics_level"]).agg(
        rows=("emp", "size"), n_naics=("naics", "nunique"),
        n_soc=("soc", "nunique"), emp=("emp", "sum"))
    print("oews_emp_industry_occ.parquet")
    print(g.to_string())


if __name__ == "__main__":
    main()
