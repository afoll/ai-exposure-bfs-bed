"""Phase 6 — creative-destruction test: AI exposure / substitution → BED dynamism.

Closes the theory section's prediction: under CES complementarity with `σ<1`,
AI-era dynamism should surface in *reallocation/exit* before *births*. With
BED in hand we now have the relevant outcomes.

Two slices, dictated by BLS's disclosure grid:

  A. NAICS-3 (well-powered, ~75 industries): job-flow components only —
     gross job gains, gross job losses, churn = gains + losses.
     **No establishment births/deaths at NAICS-3** (BLS publishes those only
     at supersector level — disclosure limit). This is the headline.

  B. BLS supersector (n≈13, coarser): all four measures including
     establishment **births** and **deaths** separately — the full creative-
     destruction cut, but power-limited.

Outcomes are clean pre→post Δ log values, 2018–19 vs 2024–25 (mirrors Phase 4
windows; excludes the 2020–21 pandemic surge). Predictors include all five
ex-ante measures and AEI realized-usage + automation share.
"""

from __future__ import annotations

import pathlib
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = pathlib.Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
FIGS = ROOT / "paper" / "figures"
TABS = ROOT / "paper" / "tables"

LATEST_AEI = "release_2026_03_24"

# BLS supersector code -> set of NAICS 2-digit prefixes it spans
SUPERSECTOR_NAICS2 = {
    "100010": ["11", "21"],          # Natural resources & mining
    "100020": ["23"],                 # Construction
    "100030": ["31", "32", "33"],     # Manufacturing
    "200010": ["42"],                 # Wholesale
    "200020": ["44", "45"],           # Retail
    "200030": ["48", "49"],           # Transportation & warehousing
    "200040": ["22"],                 # Utilities
    "200050": ["51"],                 # Information
    "200060": ["52", "53"],           # Financial activities
    "200070": ["54", "55", "56"],     # Professional & business services
    "200080": ["61", "62"],           # Education & health services
    "200090": ["71", "72"],           # Leisure & hospitality
    "200100": ["81"],                 # Other services
}


def _z(s):
    return (s - s.mean()) / s.std(ddof=0)


def _slope_r2(x, y):
    b1, b0 = np.polyfit(x, y, 1)
    r2 = np.corrcoef(x, y)[0, 1] ** 2
    return b1, r2


def _prepost_delta(df, group_col, value_col,
                    pre=(2018, 2019), post=(2024, 2025)):
    df = df[pd.to_numeric(df[value_col], errors="coerce") > 0]
    pre_m = df[df.date.dt.year.between(*pre)].groupby(group_col)[value_col].mean()
    pos_m = df[df.date.dt.year.between(*post)].groupby(group_col)[value_col].mean()
    return (np.log(pos_m) - np.log(pre_m)).replace([np.inf, -np.inf], np.nan)


def predictors_naics3():
    ex = pd.read_parquet(PROC / "exposure_industry_long.parquet")
    ex = (ex[ex.naics_level == "naics3"]
          .pivot_table(index="naics", columns="measure", values="exposure_z"))
    aei_u = (pd.read_parquet(PROC / "exposure_aei_usage_industry.parquet")
             .query("release==@LATEST_AEI and naics_level=='naics3'")
             .set_index("naics").usage_z.rename("AEI_usage"))
    aei_a = (pd.read_parquet(PROC / "exposure_aei_automation_industry.parquet")
             .query("release==@LATEST_AEI and naics_level=='naics3'")
             .set_index("naics").auto_share_z.rename("AEI_automation"))
    return ex.join(aei_u).join(aei_a)


def naics3_test():
    bed = pd.read_parquet(PROC / "bed_industry_quarterly.parquet")
    bed = bed[(bed.naics_level == "naics3") & (bed.seasonal == "U")].copy()
    bed["naics"] = bed.naics3.astype(str)

    rows = []
    deltas = {}
    for meas in ["gross_job_gains", "gross_job_losses"]:
        s = bed[bed.measure == meas].rename(columns={"value": "v"})
        deltas[meas] = _prepost_delta(s, "naics", "v")
    # churn = gains + losses (sum within industry-quarter, then pre/post delta)
    churn = (bed[bed.measure.isin(["gross_job_gains", "gross_job_losses"])]
             .groupby(["naics", "date"]).value.sum().reset_index())
    deltas["churn"] = _prepost_delta(churn, "naics", "value")

    preds = predictors_naics3()
    for outcome, d in deltas.items():
        df = d.rename("d").to_frame().join(preds, how="inner").dropna(
            subset=["d"])
        for p in preds.columns:
            s = df[[p, "d"]].dropna()
            if len(s) < 10:
                continue
            b1, r2 = _slope_r2(s[p].values, s.d.values)
            rows.append({"outcome": outcome, "predictor": p,
                         "slope": round(b1, 4), "r2": round(r2, 3),
                         "n": len(s)})
    return pd.DataFrame(rows), deltas, preds


def supersector_test():
    bed = pd.read_parquet(PROC / "bed_industry_quarterly.parquet")
    bed = bed[(bed.naics_level == "supersector") & (bed.seasonal == "U")].copy()

    # OEWS-employment-weighted aggregation of NAICS-3 exposure to BLS
    # supersectors (refinement of the earlier simple-mean approach). For each
    # NAICS-3 the weight is OEWS-2025 total employment summed across SOCs.
    oews = (pd.read_parquet(PROC / "oews_emp_industry_occ.parquet")
            .query("vintage=='2025' and naics_level=='naics3'"))
    oews_n3 = (oews.assign(naics=lambda d: d.naics.str[:3])
                   .groupby("naics", as_index=False).emp.sum())

    ex = (pd.read_parquet(PROC / "exposure_industry_long.parquet")
          .query("naics_level=='naics3'")
          .merge(oews_n3, on="naics", how="left"))
    ex["naics2"] = ex.naics.str[:2]
    aei_a = (pd.read_parquet(PROC / "exposure_aei_automation_industry.parquet")
             .query("release==@LATEST_AEI and naics_level=='naics3'")
             .merge(oews_n3, on="naics", how="left")
             .assign(naics2=lambda d: d.naics.str[:2]))

    def _wmean(d, val, w):
        s = d.dropna(subset=[val, w])
        return float((s[val] * s[w]).sum() / s[w].sum()) if s[w].sum() > 0 else np.nan

    rows_ss = []
    for ss, n2s in SUPERSECTOR_NAICS2.items():
        row = {"industry_code": ss}
        sub_ex = ex[ex.naics2.isin(n2s)]
        for meas, g in sub_ex.groupby("measure"):
            row[meas] = _wmean(g, "exposure_z", "emp")
        sub_a = aei_a[aei_a.naics2.isin(n2s)]
        row["AEI_automation"] = _wmean(sub_a, "auto_share_z", "emp")
        rows_ss.append(row)
    preds = pd.DataFrame(rows_ss).set_index("industry_code")
    preds = preds.apply(_z)   # restandardise within the 13-supersector cross-section

    rows = []
    for meas in ["estab_births", "estab_deaths",
                 "gross_job_gains", "gross_job_losses"]:
        s = bed[bed.measure == meas].rename(columns={"value": "v"})
        d = _prepost_delta(s, "industry_code", "v")
        df = d.rename("d").to_frame().join(preds, how="inner").dropna(subset=["d"])
        for p in preds.columns:
            sub = df[[p, "d"]].dropna()
            if len(sub) < 5:
                continue
            b1, r2 = _slope_r2(sub[p].values, sub.d.values)
            rows.append({"outcome": meas, "predictor": p,
                         "slope": round(b1, 4), "r2": round(r2, 3),
                         "n": len(sub)})
    return pd.DataFrame(rows)


def main():
    print("A. NAICS-3 (~75 industries; job-flow only — no births/deaths here)\n")
    tab_a, deltas, preds = naics3_test()
    print(tab_a.pivot_table(index="predictor", columns="outcome",
                            values=["slope", "r2"]).to_string())
    tab_a.to_csv(TABS / "phase6_bed_naics3.csv", index=False)

    # headline figure: AEI substitution vs Δlog(churn) at NAICS-3
    df = deltas["churn"].rename("d").to_frame().join(preds, how="inner").dropna(
        subset=["d", "AEI_automation"])
    x, y = df.AEI_automation.values, df.d.values
    b1, r2 = _slope_r2(x, y)
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    ax.scatter(x, y, s=26, color="#386641", alpha=.8,
               edgecolor="white", linewidth=.5)
    xs = np.linspace(x.min(), x.max(), 50)
    ax.plot(xs, np.polyval(np.polyfit(x, y, 1), xs), color="#264a25", lw=1.4)
    ax.axhline(0, color="0.8", lw=.8)
    ax.set_title("Task substitution vs job-churn growth (BED, NAICS-3)\n"
                 f"slope={b1:+.3f}, R²={r2:.2f}, n={len(df)}", fontsize=10)
    ax.set_xlabel("AEI automation share, z (Feb-2026)", fontsize=9)
    ax.set_ylabel("Δ log (gains+losses), 2024–25 vs 2018–19", fontsize=9)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.grid(False); fig.tight_layout()
    fig.savefig(FIGS / "phase6_substitution_vs_churn_naics3.png", dpi=200)

    print("\nB. BLS supersector (n=13; ALL FOUR series incl. births/deaths)\n")
    tab_b = supersector_test()
    print(tab_b.pivot_table(index="predictor", columns="outcome",
                            values=["slope", "r2"]).to_string())
    tab_b.to_csv(TABS / "phase6_bed_supersector.csv", index=False)
    print("\nfigure -> paper/figures/phase6_substitution_vs_churn_naics3.png")
    print("tables -> paper/tables/phase6_bed_{naics3,supersector}.csv")


if __name__ == "__main__":
    print("Phase 6 — AI exposure / substitution vs BED dynamism (exploratory):\n")
    main()
