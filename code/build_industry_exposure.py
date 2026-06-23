"""Phase 3 — OEWS-weighted occupation→industry exposure + cross-measure
correlation matrix (brief Phase-3 steps 1 & 5).

Roll SOC-keyed ex-ante measures up to industry by OEWS-2025 employment-share
weighting:
  exposure_industry = Σ_soc emp(soc,industry) · exposure(soc)  /  Σ_soc emp
at OEWS NAICS 'sector' (~NAICS-2) and 'naics3' (NAICS-3).

Measures included:
  * AIOE   — Felten SOC AIOE (direct SOC join)
  * Eloundou — GPT β=E1+0.5E2; O*NET-SOC averaged to 6-digit SOC first
  * AIIE   — Felten *published* NAICS-4 AIIE, aggregated to 3-digit (mean of
             4-digit within 3-digit; AIIE is already emp-weighted at build, so
             this is a defensible approximation — flagged)
Excluded: Webb (occ1990dd→SOC bridge = open crosswalk check-in), SML (blocked).

Outputs (data/processed/ + paper/figures/):
  exposure_industry_long.parquet, exposure_correlation_sector.csv,
  exposure_correlation_naics3.csv, exposure_correlation_naics3.png,
  bfs_national_with_exposure.parquet  (Phase-4-ready: BFS sector panel + z)
"""

from __future__ import annotations

import pathlib

import matplotlib.pyplot as plt
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
FIGS = ROOT / "paper" / "figures"
FIGS.mkdir(parents=True, exist_ok=True)

# OEWS sector NAICS  ->  BFS sector code (drops '99' unclassified)
OEWS_SECTOR_TO_BFS = {
    "11": "NAICS11", "21": "NAICS21", "22": "NAICS22", "23": "NAICS23",
    "31-33": "NAICSMNF", "42": "NAICS42", "44-45": "NAICSRET",
    "48-49": "NAICSTW", "51": "NAICS51", "52": "NAICS52", "53": "NAICS53",
    "54": "NAICS54", "55": "NAICS55", "56": "NAICS56", "61": "NAICS61",
    "62": "NAICS62", "71": "NAICS71", "72": "NAICS72", "81": "NAICS81",
}


def _z(s: pd.Series) -> pd.Series:
    return (s - s.mean()) / s.std(ddof=0)


def _weighted(emp: pd.DataFrame, expo: pd.DataFrame, col: str) -> pd.DataFrame:
    """Employment-weighted mean of `expo[col]` (keyed by soc) within naics."""
    m = emp.merge(expo[["soc", col]].dropna(), on="soc", how="inner")
    g = m.groupby("naics").apply(
        lambda d: pd.Series({
            "exposure": (d.emp * d[col]).sum() / d.emp.sum(),
            "soc_cov": d.soc.nunique(),
            "emp_cov": d.emp.sum(),
        }), include_groups=False).reset_index()
    return g


def main() -> None:
    oews = pd.read_parquet(PROC / "oews_emp_industry_occ.parquet")
    oews = oews[oews.vintage == "2025"].copy()

    aioe = pd.read_parquet(PROC / "exposure_aioe_aioe_soc.parquet")  # soc, aioe
    el = pd.read_parquet(PROC / "exposure_eloundou_onetsoc.parquet")
    el["soc"] = el.onet_soc.astype(str).str.split(".").str[0]
    el = el.groupby("soc", as_index=False).dv_rating_beta.mean()  # ->SOC6

    measures = {"AIOE": (aioe, "aioe"), "Eloundou_GPT": (el, "dv_rating_beta")}

    long = []
    for level in ["sector", "naics3"]:
        emp = oews[oews.naics_level == level][["naics", "soc", "emp"]]
        for name, (df, col) in measures.items():
            g = _weighted(emp, df, col)
            g["measure"] = name
            g["naics_level"] = level
            long.append(g)

    ind = pd.concat(long, ignore_index=True)

    # published AIIE: NAICS-4 -> NAICS-3 (mean within 3-digit)
    aiie4 = pd.read_parquet(PROC / "exposure_aioe_aiie_naics4.parquet")
    aiie4["naics3"] = aiie4.naics4.str[:3]
    aiie3 = (aiie4.groupby("naics3", as_index=False).aiie.mean()
             .rename(columns={"naics3": "naics", "aiie": "exposure"}))
    aiie3["measure"] = "AIIE_published"
    aiie3["naics_level"] = "naics3"
    # OEWS naics3 codes are 6-char padded (113000); AIIE naics3 is '113'
    ind.loc[ind.naics_level == "naics3", "naics"] = (
        ind.loc[ind.naics_level == "naics3", "naics"].str[:3])
    ind = pd.concat([ind, aiie3], ignore_index=True)

    # AIIE at OEWS sector level: NAICS-4 -> 2-digit, collapsing
    # 31-33 (mfg), 44-45 (retail), 48-49 (transport) per BLS convention.
    # Simple mean within sector, mirroring the NAICS-3 aggregation above.
    def _aiie4_to_sector(d2: str) -> str:
        if d2 in {"31", "32", "33"}:
            return "31-33"
        if d2 in {"44", "45"}:
            return "44-45"
        if d2 in {"48", "49"}:
            return "48-49"
        return d2
    aiie4_sec = aiie4.copy()
    aiie4_sec["sector"] = aiie4_sec.naics4.str[:2].map(_aiie4_to_sector)
    aiie_sec = (aiie4_sec.groupby("sector", as_index=False).aiie.mean()
                .rename(columns={"sector": "naics", "aiie": "exposure"}))
    aiie_sec["measure"] = "AIIE_published"
    aiie_sec["naics_level"] = "sector"
    ind = pd.concat([ind, aiie_sec], ignore_index=True)

    ind["exposure_z"] = ind.groupby(["measure", "naics_level"]).exposure.transform(_z)
    ind.to_parquet(PROC / "exposure_industry_long.parquet", index=False)
    print(f"  exposure_industry_long: {ind.shape} "
          f"measures={sorted(ind.measure.unique())}")

    # ---- cross-measure correlation matrices ----
    for level in ["sector", "naics3"]:
        wide = (ind[ind.naics_level == level]
                .pivot_table(index="naics", columns="measure",
                             values="exposure_z"))
        pear = wide.corr(method="pearson").round(3)
        spear = wide.corr(method="spearman").round(3)
        pear.to_csv(PROC / f"exposure_correlation_{level}.csv")
        print(f"\n  Pearson correlation ({level}, n_naics="
              f"{wide.dropna().shape[0]}):")
        print(pear.to_string())
        if level == "naics3":
            fig, ax = plt.subplots(figsize=(4.6, 4))
            im = ax.imshow(pear.values, vmin=-1, vmax=1, cmap="RdBu_r")
            ax.set_xticks(range(len(pear)))
            ax.set_xticklabels(pear.columns, rotation=45, ha="right",
                               fontsize=8)
            ax.set_yticks(range(len(pear)))
            ax.set_yticklabels(pear.index, fontsize=8)
            for i in range(len(pear)):
                for j in range(len(pear)):
                    ax.text(j, i, f"{pear.values[i, j]:.2f}", ha="center",
                            va="center", fontsize=8,
                            color="white" if abs(pear.values[i, j]) > .6
                            else "black")
            ax.set_title("Ex-ante AI exposure: cross-measure\n"
                         "correlation (NAICS-3, OEWS-2025 weighted)",
                         fontsize=10)
            fig.colorbar(im, fraction=0.046, pad=0.04)
            fig.tight_layout()
            fig.savefig(FIGS / "exposure_correlation_naics3.png", dpi=200)
            print("  figure -> paper/figures/exposure_correlation_naics3.png")

    # ---- Phase-4-ready: attach sector exposure to the BFS national panel ----
    sec = ind[ind.naics_level == "sector"].copy()
    sec["bfs_sector"] = sec.naics.map(OEWS_SECTOR_TO_BFS)
    sec = sec.dropna(subset=["bfs_sector"])
    pivot = sec.pivot_table(index="bfs_sector", columns="measure",
                            values="exposure_z")
    pivot.columns = [f"expo_z_{c}" for c in pivot.columns]
    bfs = pd.read_parquet(PROC / "bfs_national_naics_month.parquet")
    merged = bfs.merge(pivot, left_on="naics_sector", right_index=True,
                       how="left")
    merged.to_parquet(PROC / "bfs_national_with_exposure.parquet", index=False)
    cov = merged[[c for c in merged if c.startswith("expo_z_")]].notna().all(axis=1)
    print(f"\n  bfs_national_with_exposure: {merged.shape} "
          f"({cov.mean():.0%} of rows have all sector-exposure measures)")


if __name__ == "__main__":
    print("Building OEWS-weighted industry exposure + correlation:")
    main()
    print("\nDone -> data/processed/  (Webb: occ1990dd bridge; SML: blocked)")
