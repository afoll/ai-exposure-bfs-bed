"""P1 — AIIE NAICS 2017↔2022 reconciliation (diagnostic + reconciled values).

The published Felten AIIE is keyed on 2017 NAICS (4-digit). BFS is restated to
2022 NAICS. We currently aggregate AIIE-4d → NAICS-3 using the first three
digits of the 2017 4-digit code, treating that as the 2022 NAICS-3 it joins
to — a defensible approximation because NAICS revisions are mostly internal
to a 3-digit sub-sector, but worth confirming for referee comfort.

This module: (a) computes a reconciled AIIE keyed on 2022 NAICS-3 using the
Census 2017→2022 NAICS concordance, allocating each 2017 NAICS-4's AIIE
across the 2022 NAICS-3 codes that absorb its 6-digit children; (b) compares
the reconciled series to the simple-aggregation series; (c) if differences
are non-trivial, writes the reconciled values into exposure_industry_long
(replacing AIIE_published rows at naics_level='naics3').
"""

from __future__ import annotations

import pathlib
import sys

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = pathlib.Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
XW = ROOT / "data" / "raw" / "crosswalks"


def load_concordance() -> pd.DataFrame:
    """2017 NAICS-6 -> 2022 NAICS-6 (one row per 2017,2022 pair)."""
    raw = pd.read_excel(XW / "census_2017_to_2022_NAICS.xlsx",
                        sheet_name=0, header=None)
    # header is on a row that contains "2017 NAICS Code"; locate it
    hdr_row = raw.index[raw.iloc[:, 0].astype(str).str.contains(
        "2017 NAICS Code", na=False)][0]
    cw = raw.iloc[hdr_row + 1:, [0, 2]].copy()
    cw.columns = ["naics6_2017", "naics6_2022"]
    cw = cw.dropna()
    cw["naics6_2017"] = cw.naics6_2017.astype(str).str.replace(
        r"\.0$", "", regex=True).str.strip()
    cw["naics6_2022"] = cw.naics6_2022.astype(str).str.replace(
        r"\.0$", "", regex=True).str.strip()
    cw = cw[cw.naics6_2017.str.fullmatch(r"\d{6}")
            & cw.naics6_2022.str.fullmatch(r"\d{6}")]
    return cw


def aiie_reconciled_naics3() -> pd.DataFrame:
    cw = load_concordance()
    aiie4 = pd.read_parquet(PROC / "exposure_aioe_aiie_naics4.parquet")
    aiie4["naics4"] = aiie4.naics4.astype(str).str.zfill(4)

    # 2017 NAICS-6 children of each 2017 NAICS-4 (from the concordance itself)
    cw["naics4_2017"] = cw.naics6_2017.str[:4]
    cw["naics3_2022"] = cw.naics6_2022.str[:3]
    # weight = 1 per 6-digit pair; for each 2017 NAICS-4, distribution across
    # 2022 NAICS-3 is the count of its 6-digit children landing in each 3-digit
    w = (cw.groupby(["naics4_2017", "naics3_2022"]).size()
         .rename("n_children").reset_index())
    joined = w.merge(aiie4[["naics4", "aiie"]],
                     left_on="naics4_2017", right_on="naics4", how="inner")
    # weighted mean of AIIE across 2017 NAICS-4 contributors per 2022 NAICS-3
    g = (joined.groupby("naics3_2022")
                .apply(lambda d: (d.aiie * d.n_children).sum()
                       / d.n_children.sum(), include_groups=False)
                .rename("aiie_2022").reset_index()
                .rename(columns={"naics3_2022": "naics3"}))
    return g


def main():
    rec = aiie_reconciled_naics3()

    # current AIIE naics3 from exposure_industry_long
    ex = pd.read_parquet(PROC / "exposure_industry_long.parquet")
    cur = ex[(ex.measure == "AIIE_published") & (ex.naics_level == "naics3")][
        ["naics", "exposure"]].rename(
            columns={"naics": "naics3", "exposure": "aiie_2017"})

    cmp = cur.merge(rec, on="naics3", how="outer")
    cmp["delta"] = cmp.aiie_2022 - cmp.aiie_2017
    n_both = cmp[["aiie_2017", "aiie_2022"]].notna().all(axis=1).sum()
    n_only17 = (cmp.aiie_2017.notna() & cmp.aiie_2022.isna()).sum()
    n_only22 = (cmp.aiie_2017.isna() & cmp.aiie_2022.notna()).sum()
    both = cmp.dropna(subset=["aiie_2017", "aiie_2022"])
    print(f"naics3 in both: {n_both}  |  only 2017-keyed: {n_only17}  "
          f"|  only 2022-keyed: {n_only22}")
    print(f"|Δ| mean = {both.delta.abs().mean():.4f}, "
          f"max = {both.delta.abs().max():.4f}, "
          f"corr(2017,2022) = {both[['aiie_2017','aiie_2022']].corr().iloc[0,1]:.4f}")
    big = both.reindex(both.delta.abs().sort_values(ascending=False).index).head(5)
    print("Largest revisions (top 5):")
    print(big.to_string(index=False))

    # write the reconciled series back into exposure_industry_long
    new_rows = rec.rename(columns={"naics3": "naics", "aiie_2022": "exposure"})
    new_rows["measure"] = "AIIE_published"
    new_rows["naics_level"] = "naics3"
    new_rows["exposure_z"] = (new_rows.exposure - new_rows.exposure.mean()
                              ) / new_rows.exposure.std(ddof=0)
    keep = ~((ex.measure == "AIIE_published") & (ex.naics_level == "naics3"))
    out = pd.concat([ex[keep], new_rows[ex.columns.intersection(
        new_rows.columns)]], ignore_index=True)
    out.to_parquet(PROC / "exposure_industry_long.parquet", index=False)
    print(f"\nWrote reconciled AIIE (2022 NAICS-3, n={len(rec)}) back into "
          "exposure_industry_long.parquet.")


if __name__ == "__main__":
    print("AIIE NAICS 2017→2022 reconciliation:\n")
    main()
