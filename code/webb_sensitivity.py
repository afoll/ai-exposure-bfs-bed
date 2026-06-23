"""Robustness (audit L2/L3/L4): is Webb's near-orthogonality to the capability
family and its negative correlation with SML an artifact of (i) Webb's thinner
SOC coverage (~313 of ~830 SOCs) or (ii) the unweighted occ1990dd->SOC
collapse used in build_webb_industry.py?

We re-derive NAICS-3 industry exposure for AIOE, Eloundou, SML and Webb from
their SOC-level scores using the identical OEWS-2025 employment-weighted
occupation->industry roll-up (the technique used for every ex-ante measure),
and recompute the cross-measure NAICS-3 correlation matrix under three regimes:

  A. full coverage            - each measure on its own SOC support (baseline,
                                reproduces the headline matrix).
  B. common SOC support       - ALL measures restricted to the SOCs Webb covers
                                (and that all four share) -> removes any
                                coverage-driven difference.
  C. Webb, labour-supply-weighted occ1990dd->SOC collapse (lswt2010) instead of
                                the unweighted mean, full coverage.

If Webb stays orthogonal to the capability family and negative on SML under B
and C, the key measurement finding is not a coverage/aggregation artifact.

Outputs: paper/tables/webb_sensitivity_correlations.csv (+ console).
"""

from __future__ import annotations

import pathlib
import sys

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = pathlib.Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
RAW = ROOT / "data" / "raw"
XW = RAW / "crosswalks"
TABS = ROOT / "paper" / "tables"


def _z(s: pd.Series) -> pd.Series:
    return (s - s.mean()) / s.std(ddof=0)


# ---------- SOC-level scores ----------

def soc_scores() -> dict[str, pd.Series]:
    """Return {measure: Series indexed by 6-digit SOC} for AIOE/Eloundou/SML."""
    out = {}
    aioe = pd.read_parquet(PROC / "exposure_aioe_aioe_soc.parquet")
    out["AIOE"] = aioe.set_index(aioe.soc.astype(str))["aioe"]

    el = pd.read_parquet(PROC / "exposure_eloundou_onetsoc.parquet")
    el["soc"] = el.onet_soc.astype(str).str.split(".").str[0]
    out["Eloundou"] = el.groupby("soc").dv_rating_beta.mean()

    sml = pd.read_parquet(PROC / "exposure_sml_soc.parquet")
    out["SML"] = sml.set_index(sml.soc.astype(str))["sml"]
    return out


def _webb_crosswalk() -> pd.DataFrame:
    """occ1990dd -> 2018 SOC bridge with the occ1990dd labour-supply weight."""
    webb = pd.read_parquet(PROC / "exposure_webb_occ1990dd.parquet")
    webb["occ1990dd"] = pd.to_numeric(webb.occ1990dd, errors="coerce")
    wt = "lswt2010" if "lswt2010" in webb.columns else None

    dd = pd.read_stata(XW / "occ2010_occ1990dd.dta")
    dd["occ"] = dd.occ.astype(str).str.zfill(4)
    dd["occ1990dd"] = pd.to_numeric(dd.occ1990dd, errors="coerce")

    cw = pd.read_excel(XW / "census_2018_occ_code_list_and_crosswalk.xlsx",
                       sheet_name="2010 to 2018 Crosswalk ", header=3)
    cw = cw.rename(columns={"2010 Census Code": "occ",
                            "2018 SOC Code": "soc"})[["occ", "soc"]]
    cw["occ"] = cw.occ.astype(str).str.strip().str.zfill(4)
    cw["soc"] = cw.soc.astype(str).str.strip()

    cols = ["occ1990dd", "pct_ai"] + ([wt] if wt else [])
    m = (webb[cols].merge(dd, on="occ1990dd", how="inner")
                   .merge(cw, on="occ", how="inner"))
    if wt is None:
        m["lswt2010"] = 1.0
    return m


def webb_soc(weighted: bool) -> pd.Series:
    """Webb pct_ai collapsed to 6-digit SOC, unweighted or lswt2010-weighted."""
    m = _webb_crosswalk()
    if weighted:
        g = (m.groupby("soc")
               .apply(lambda d: np.average(d.pct_ai, weights=d.lswt2010)
                      if d.lswt2010.sum() > 0 else d.pct_ai.mean(),
                      include_groups=False))
    else:
        g = m.groupby("soc").pct_ai.mean()
    g.index = g.index.astype(str)
    return g.rename("Webb")


# ---------- occupation -> NAICS-3 roll-up ----------

def _oews_naics3() -> pd.DataFrame:
    o = (pd.read_parquet(PROC / "oews_emp_industry_occ.parquet")
         .query("vintage=='2025' and naics_level=='naics3'")
         [["naics", "soc", "emp"]].copy())
    o["soc"] = o.soc.astype(str)
    o["naics3"] = o.naics.astype(str).str[:3]
    return o


def industry_exposure(score: pd.Series, oews: pd.DataFrame,
                      soc_subset: set | None = None) -> pd.Series:
    """OEWS-employment-weighted NAICS-3 exposure for a SOC-keyed score."""
    sc = score.dropna()
    if soc_subset is not None:
        sc = sc[sc.index.isin(soc_subset)]
    m = oews.merge(sc.rename("v"), left_on="soc", right_index=True, how="inner")
    g = (m.groupby("naics3")
           .apply(lambda d: (d.emp * d.v).sum() / d.emp.sum(),
                  include_groups=False))
    return _z(g)


def corr_matrix(scores: dict[str, pd.Series], oews: pd.DataFrame,
                soc_subset: set | None = None) -> pd.DataFrame:
    cols = {k: industry_exposure(v, oews, soc_subset) for k, v in scores.items()}
    wide = pd.DataFrame(cols)
    return wide.corr(method="pearson")


def main() -> None:
    oews = _oews_naics3()
    base = soc_scores()

    # ---- A: full coverage (baseline; unweighted Webb) ----
    scores_A = {**base, "Webb": webb_soc(weighted=False)}
    cov = {k: int(v.dropna().index.isin(oews.soc.unique()).sum())
           for k, v in scores_A.items()}
    print("SOC coverage matched into OEWS NAICS-3:", cov)
    corr_A = corr_matrix(scores_A, oews)
    print("\nA. Full coverage NAICS-3 correlation (Pearson):")
    print(corr_A.round(3).to_string())

    # ---- B: common SOC support across all four measures ----
    common = set.intersection(*[set(v.dropna().index) for v in scores_A.values()])
    common &= set(oews.soc.unique())
    print(f"\nCommon SOC support across all 4 measures (in OEWS): n={len(common)}")
    corr_B = corr_matrix(scores_A, oews, soc_subset=common)
    print("\nB. Common-support NAICS-3 correlation (Pearson):")
    print(corr_B.round(3).to_string())

    # ---- C: Webb with lswt2010-weighted occ1990dd->SOC collapse ----
    out_rows = []
    try:
        scores_C = {**base, "Webb": webb_soc(weighted=True)}
        corr_C = corr_matrix(scores_C, oews)
        print("\nC. Webb (lswt2010-weighted collapse), full coverage:")
        print(corr_C.round(3).to_string())
    except Exception as e:  # crosswalk weight unavailable
        corr_C = None
        print(f"\nC. skipped (lswt-weighted Webb unavailable: {e})")

    # ---- compact summary: Webb's correlation with the other measures ----
    def webb_row(corr, label):
        if corr is None or "Webb" not in corr:
            return
        for other in ["AIOE", "Eloundou", "SML"]:
            if other in corr.columns:
                out_rows.append({"regime": label, "pair": f"Webb-{other}",
                                 "pearson_r": round(float(corr.loc["Webb", other]), 3)})

    webb_row(corr_A, "A_full_coverage")
    webb_row(corr_B, "B_common_support")
    webb_row(corr_C, "C_webb_lswt_weighted")
    summ = pd.DataFrame(out_rows)
    summ.to_csv(TABS / "webb_sensitivity_correlations.csv", index=False)
    print("\nWebb cross-measure correlations across regimes:")
    print(summ.to_string(index=False))
    print("\ntable -> paper/tables/webb_sensitivity_correlations.csv")


if __name__ == "__main__":
    print("Webb sensitivity — coverage + aggregation robustness:\n")
    main()
