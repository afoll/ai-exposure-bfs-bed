"""Phase 3 — standardized ex-ante exposure measures (unblocked subset).

Available WITHOUT OEWS:
  * AIOE: ships AIIE at 4-digit NAICS (Felten-Raj-Seamans Appendix B) and AIOE
    at SOC (Appendix A). Industry exposure is therefore usable now.
  * Eloundou: occupation (O*NET-SOC) only -> needs OEWS to reach industry;
    staged here at occupation level for the later weighting step.

BLOCKED (need OEWS / user drops): Webb, SML industry aggregation, and the
employment-weighted occupation->industry roll-up of AIOE/Eloundou. The
cross-measure NAICS correlation matrix (brief step 5) is therefore PARTIAL
until those arrive.

NAICS-vintage note: AIOE AIIE is published on the 2017 NAICS the original
paper used; BFS is restated to 2022 NAICS. The 4-digit->sector concordance
and 2017<->2022 handling is a Phase-3 user check-in (DECISIONS) — here we
produce the published 4-digit series + a PROVISIONAL unweighted NAICS-2
aggregate (employment-weighted aggregation requires OEWS/CBP).
"""

from __future__ import annotations

import pathlib

import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROC = ROOT / "data" / "processed"
PROC.mkdir(parents=True, exist_ok=True)
AIOE_XLSX = RAW / "aioe" / "AIOE_repo" / "AIOE_DataAppendix.xlsx"

# BFS NAICS-2 sector code -> set of 2-digit NAICS prefixes it spans
BFS_SECTOR_PREFIX = {
    "NAICS11": ["11"], "NAICS21": ["21"], "NAICS22": ["22"], "NAICS23": ["23"],
    "NAICSMNF": ["31", "32", "33"], "NAICS42": ["42"],
    "NAICSRET": ["44", "45"], "NAICSTW": ["48", "49"], "NAICS51": ["51"],
    "NAICS52": ["52"], "NAICS53": ["53"], "NAICS54": ["54"], "NAICS55": ["55"],
    "NAICS56": ["56"], "NAICS61": ["61"], "NAICS62": ["62"], "NAICS71": ["71"],
    "NAICS72": ["72"], "NAICS81": ["81"],
}


def _z(s: pd.Series) -> pd.Series:
    return (s - s.mean()) / s.std(ddof=0)


def build_aioe() -> None:
    aiie = pd.read_excel(AIOE_XLSX, sheet_name="Appendix B")
    aiie.columns = ["naics4", "industry_title", "aiie"]
    aiie["naics4"] = aiie.naics4.astype(str).str.strip()
    aiie["aiie_z"] = _z(aiie.aiie)
    aiie.to_parquet(PROC / "exposure_aioe_aiie_naics4.parquet", index=False)
    print(f"  exposure_aioe_aiie_naics4: {aiie.shape} "
          f"(z mean={aiie.aiie_z.mean():.2g} sd={aiie.aiie_z.std(ddof=0):.3g})")

    # PROVISIONAL unweighted roll-up to BFS NAICS-2 sectors
    aiie["naics2"] = aiie.naics4.str[:2]
    rows = []
    for sector, prefixes in BFS_SECTOR_PREFIX.items():
        sub = aiie[aiie.naics2.isin(prefixes)]
        if len(sub):
            rows.append({"bfs_sector": sector, "n_naics4": len(sub),
                         "aiie_unweighted": sub.aiie.mean()})
    sec = pd.DataFrame(rows)
    sec["aiie_unweighted_z"] = _z(sec.aiie_unweighted)
    sec["weighting"] = "UNWEIGHTED_PROVISIONAL_pending_OEWS"
    sec.to_parquet(PROC / "exposure_aioe_aiie_bfs_sector.parquet", index=False)
    print(f"  exposure_aioe_aiie_bfs_sector: {sec.shape} PROVISIONAL "
          f"(unweighted; employment weights need OEWS)")

    # AIOE by SOC — staged for the OEWS-weighted occupation->industry step
    aioe = pd.read_excel(AIOE_XLSX, sheet_name="Appendix A")
    aioe.columns = ["soc", "occupation_title", "aioe"]
    aioe["soc"] = aioe.soc.astype(str).str.strip()
    aioe["aioe_z"] = _z(aioe.aioe)
    aioe.to_parquet(PROC / "exposure_aioe_aioe_soc.parquet", index=False)
    print(f"  exposure_aioe_aioe_soc: {aioe.shape} (staged for OEWS step)")


def build_eloundou() -> None:
    f = (RAW / "eloundou_gpt" / "GPTs-are-GPTs_repo" / "data" / "occ_level.csv")
    e = pd.read_csv(f)
    e = e.rename(columns={"O*NET-SOC Code": "onet_soc", "Title": "title"})
    # beta = E1 + .5*E2 is the paper's preferred headline exposure
    for col in ["dv_rating_beta", "human_rating_beta"]:
        e[col + "_z"] = _z(e[col])
    e.to_parquet(PROC / "exposure_eloundou_onetsoc.parquet", index=False)
    print(f"  exposure_eloundou_onetsoc: {e.shape} "
          f"(occupation-level; needs OEWS for industry)")


if __name__ == "__main__":
    print("Building standardized exposure measures (unblocked subset):")
    build_aioe()
    build_eloundou()
    print("Done -> data/processed/  (Webb/SML + weighted roll-up pending OEWS)")
