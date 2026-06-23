"""Phase 3 — roll Webb (2020) up to NAICS industry exposure.

Crosswalk chain (user-ruled 2026-05-18, occ2010 chain — vintage-matched to
Webb's ACS-2010 labor-supply weights):

  Webb occ1990dd
    --ddorn occ2010_occ1990dd.dta-->        Census-2010 occ code
    --census '2010 to 2018 Crosswalk'-->    2018 SOC code
    --OEWS-2025 employment weights-->        NAICS sector / NAICS-3

occ1990dd is coarser than SOC: a Webb score is held constant across the SOCs
its occ1990dd expands to, then OEWS employment weights do the industry
aggregation — exactly how Webb derives industry exposure in the paper. Where
several occ1990dd hit one SOC, scores are averaged. Headline = pct_ai.
Outputs append measure 'Webb_AI' to exposure_industry_long and refresh the
correlation matrix, figure, and bfs_national_with_exposure.
"""

from __future__ import annotations

import pathlib
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # Windows cp1252

import matplotlib.pyplot as plt
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROC = ROOT / "data" / "processed"
FIGS = ROOT / "paper" / "figures"
XW = RAW / "crosswalks"


def _z(s: pd.Series) -> pd.Series:
    return (s - s.mean()) / s.std(ddof=0)


def webb_to_soc() -> pd.DataFrame:
    webb = pd.read_parquet(PROC / "exposure_webb_occ1990dd.parquet")
    webb["occ1990dd"] = pd.to_numeric(webb.occ1990dd, errors="coerce")

    dd = pd.read_stata(XW / "occ2010_occ1990dd.dta")
    dd["occ"] = dd.occ.astype(str).str.zfill(4)          # Census-2010 occ code
    dd["occ1990dd"] = pd.to_numeric(dd.occ1990dd, errors="coerce")

    cw = pd.read_excel(XW / "census_2018_occ_code_list_and_crosswalk.xlsx",
                        sheet_name="2010 to 2018 Crosswalk ", header=3)
    cw = cw.rename(columns={"2010 Census Code": "occ",
                            "2018 SOC Code": "soc"})[["occ", "soc"]]
    cw["occ"] = cw.occ.astype(str).str.strip().str.zfill(4)
    cw["soc"] = cw.soc.astype(str).str.strip()

    m = (webb.merge(dd, on="occ1990dd", how="inner")
             .merge(cw, on="occ", how="inner"))
    # one Webb score per SOC (avg if several occ1990dd reach the same SOC)
    soc = (m.groupby("soc")[["pct_ai", "pct_software", "pct_robot"]]
             .mean().reset_index())
    print(f"  Webb→SOC: {webb.occ1990dd.nunique()} occ1990dd → "
          f"{soc.soc.nunique()} SOC (via {dd.occ.nunique()} census-2010 codes)")
    return soc


def main() -> None:
    soc = webb_to_soc()
    oews = pd.read_parquet(PROC / "oews_emp_industry_occ.parquet")
    oews = oews[oews.vintage == "2025"]
    ind = pd.read_parquet(PROC / "exposure_industry_long.parquet")
    ind = ind[ind.measure != "Webb_AI"]                  # idempotent

    rows = []
    for level in ["sector", "naics3"]:
        emp = oews[oews.naics_level == level][["naics", "soc", "emp"]]
        mm = emp.merge(soc[["soc", "pct_ai"]], on="soc", how="inner")
        g = (mm.groupby("naics")
               .apply(lambda d: (d.emp * d.pct_ai).sum() / d.emp.sum(),
                      include_groups=False)
               .rename("exposure").reset_index())
        if level == "naics3":
            g["naics"] = g.naics.str[:3]
        g["measure"] = "Webb_AI"
        g["naics_level"] = level
        rows.append(g)
        cov = mm.soc.nunique()
        print(f"  {level}: SOC matched into OEWS = {cov}")
    wi = pd.concat(rows, ignore_index=True)
    wi["exposure_z"] = wi.groupby(["measure", "naics_level"]).exposure.transform(_z)
    ind = pd.concat([ind, wi], ignore_index=True)
    ind.to_parquet(PROC / "exposure_industry_long.parquet", index=False)

    order = ["AIIE_published", "AIOE", "Eloundou_GPT", "SML", "Webb_AI"]
    for level in ["sector", "naics3"]:
        wide = (ind[ind.naics_level == level]
                .pivot_table(index="naics", columns="measure",
                             values="exposure_z"))
        wide = wide[[c for c in order if c in wide.columns]]
        pear = wide.corr().round(3)
        pear.to_csv(PROC / f"exposure_correlation_{level}.csv")
        print(f"\n  Pearson correlation ({level}, n={wide.dropna().shape[0]}):")
        print(pear.to_string())

    wide = (ind[ind.naics_level == "naics3"]
            .pivot_table(index="naics", columns="measure", values="exposure_z"))
    wide = wide[[c for c in order if c in wide.columns]]
    pear = wide.corr().round(3)
    fig, ax = plt.subplots(figsize=(5.6, 4.8))
    im = ax.imshow(pear.values, vmin=-1, vmax=1, cmap="RdBu_r")
    ax.set_xticks(range(len(pear))); ax.set_yticks(range(len(pear)))
    ax.set_xticklabels(pear.columns, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(pear.index, fontsize=8)
    for i in range(len(pear)):
        for j in range(len(pear)):
            v = pear.values[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8,
                    color="white" if abs(v) > .6 else "black")
    ax.set_title("Ex-ante AI exposure: cross-measure correlation\n"
                 "(NAICS-3, OEWS-2025 weighted)", fontsize=10)
    fig.colorbar(im, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(FIGS / "exposure_correlation_naics3.png", dpi=200)
    print("  figure -> paper/figures/exposure_correlation_naics3.png")

    from build_industry_exposure import OEWS_SECTOR_TO_BFS
    sec = ind[ind.naics_level == "sector"].copy()
    sec["bfs_sector"] = sec.naics.map(OEWS_SECTOR_TO_BFS)
    sec = sec.dropna(subset=["bfs_sector"])
    piv = sec.pivot_table(index="bfs_sector", columns="measure",
                          values="exposure_z")
    piv.columns = [f"expo_z_{c}" for c in piv.columns]
    bfs = pd.read_parquet(PROC / "bfs_national_naics_month.parquet")
    bfs.merge(piv, left_on="naics_sector", right_index=True, how="left"
              ).to_parquet(PROC / "bfs_national_with_exposure.parquet",
                           index=False)
    print("  bfs_national_with_exposure refreshed (+Webb_AI)")


if __name__ == "__main__":
    print("Rolling Webb up to industry (occ2010 chain):")
    main()
    print("\nDone -> data/processed/  All 5 ex-ante measures now at NAICS.")
