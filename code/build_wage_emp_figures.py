"""Wage-and-headcount-by-exposure figures (back-pocket extension).

The §7 black-box reading is: AI-capability-exposed incumbents shed labour
(losses up) without expanding (gains flat). A wage-channel story would
sharpen that into: incumbents augment retained workers with AI, pay them
more, and cut headcount. This script tests that visually using the OEWS
2018 vs 2025 vintages already in the repo.

For each NAICS-3, employment-weighted mean annual wage across occupations
within industry gives an industry-level wage; TOT_EMP summed across
occupations gives industry headcount. Δlog(wage) and Δlog(emp) are then
2018→2025 changes. These are rolled to BLS supersector using OEWS-2025
NAICS-3 employment weights (same procedure as F7/F8), then z'd across the
13-supersector cross-section.

Outputs:
  paper/figures/phase8_wage_emp_AIOE.png       (side-by-side, ex-ante)
  paper/figures/phase8_wage_emp_AEI.png        (side-by-side, realised)
  paper/tables/phase8_wage_emp_slopes.csv      (NAICS-3 slopes, all 5 measures + AEI)
"""

from __future__ import annotations

import pathlib
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = pathlib.Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "oews"
PROC = ROOT / "data" / "processed"
FIGS = ROOT / "paper" / "figures"
TABS = ROOT / "paper" / "tables"

LATEST_AEI = "release_2026_03_24"

# Match F7/F8 supersector mapping
SUPERSECTOR_NAICS2 = {
    "100010": (["11", "21"], "Nat resources & mining"),
    "100020": (["23"], "Construction"),
    "100030": (["31", "32", "33"], "Manufacturing"),
    "200010": (["42"], "Wholesale"),
    "200020": (["44", "45"], "Retail"),
    "200030": (["48", "49"], "Trans. & warehousing"),
    "200040": (["22"], "Utilities"),
    "200050": (["51"], "Information"),
    "200060": (["52", "53"], "Financial"),
    "200070": (["54", "55", "56"], "Prof. & business svc."),
    "200080": (["61", "62"], "Education & health"),
    "200090": (["71", "72"], "Leisure & hospitality"),
    "200100": (["81"], "Other services"),
}

# Project palette
COLOR_S01 = "#9c2a2a"   # AIOE / ex-ante capability
COLOR_S05 = "#1b4965"   # AEI substitution


def _strip(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(False)


def _load_oews(path: pathlib.Path) -> pd.DataFrame:
    """NAICS-3-level OEWS slice: NAICS-3 industry × SOC occupation.

    Schema differs across vintages: 2018 uses `occ_group`; 2025 uses
    `o_group`. NAICS in both vintages is 6-digit padded; the nat3d file
    reports 3-digit aggregates as the first three digits with trailing
    zeros, so we slice to [:3].
    """
    d = pd.read_excel(path)
    d.columns = [c.lower() for c in d.columns]
    for c in ("tot_emp", "a_mean"):
        d[c] = pd.to_numeric(d[c], errors="coerce")
    d["naics"] = d.naics.astype(str).str.replace("-", "", regex=False).str[:3]
    grp_col = "occ_group" if "occ_group" in d.columns else "o_group"
    d = d[d[grp_col].astype(str).str.lower() == "detailed"]
    d = d.dropna(subset=["tot_emp", "a_mean"])
    return d[["naics", "occ_code", "tot_emp", "a_mean"]]


def industry_wage_emp() -> pd.DataFrame:
    """NAICS-3 employment-weighted mean wage and total employment, 2018 vs 2025."""
    out = []
    for vintage, fname in (("2018", "oesm18in4/nat3d_M2018_dl.xlsx"),
                            ("2025", "oesm25in4/nat3d_M2025_dl.xlsx")):
        d = _load_oews(RAW / fname)
        g = d.groupby("naics").apply(
            lambda s: pd.Series({
                "emp": s.tot_emp.sum(),
                "wage": (s.tot_emp * s.a_mean).sum() / s.tot_emp.sum(),
            }), include_groups=False).reset_index()
        g["vintage"] = vintage
        out.append(g)
    w = pd.concat(out, ignore_index=True)
    wide = w.pivot(index="naics", columns="vintage", values=["emp", "wage"])
    wide.columns = [f"{a}_{b}" for a, b in wide.columns]
    wide = wide.dropna().reset_index()
    wide["dlog_wage"] = np.log(wide.wage_2025) - np.log(wide.wage_2018)
    wide["dlog_emp"] = np.log(wide.emp_2025) - np.log(wide.emp_2018)
    return wide


def predictors_naics3() -> pd.DataFrame:
    ex = (pd.read_parquet(PROC / "exposure_industry_long.parquet")
          .query("naics_level=='naics3'")
          .pivot_table(index="naics", columns="measure", values="exposure_z"))
    aei = (pd.read_parquet(PROC / "exposure_aei_automation_industry.parquet")
           .query("release==@LATEST_AEI and naics_level=='naics3'")
           .set_index("naics").auto_share_z.rename("AEI_automation"))
    return ex.join(aei, how="outer")


def naics3_slopes(we: pd.DataFrame, preds: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for outcome in ("dlog_wage", "dlog_emp"):
        for col in preds.columns:
            s = (we.set_index("naics")[[outcome]]
                 .join(preds[[col]], how="inner").dropna())
            if len(s) < 10:
                continue
            x, y = s[col].values, s[outcome].values
            b1, _ = np.polyfit(x, y, 1)
            r2 = float(np.corrcoef(x, y)[0, 1] ** 2)
            rows.append({"outcome": outcome, "predictor": col,
                         "slope": round(b1, 4), "r2": round(r2, 3),
                         "n": len(s)})
    return pd.DataFrame(rows)


def supersector_aggregate(we: pd.DataFrame) -> pd.DataFrame:
    """OEWS-2025-employment-weighted Δlog(wage) and Δlog(emp) by supersector."""
    oews = (pd.read_parquet(PROC / "oews_emp_industry_occ.parquet")
            .query("vintage=='2025' and naics_level=='naics3'")
            .assign(naics=lambda d: d.naics.str[:3])
            .groupby("naics", as_index=False).emp.sum()
            .rename(columns={"emp": "emp_weight"}))
    a = we.merge(oews, on="naics", how="left").dropna(subset=["emp_weight"])
    a["naics2"] = a.naics.str[:2]
    rows = []
    for ss, (n2s, label) in SUPERSECTOR_NAICS2.items():
        sub = a[a.naics2.isin(n2s)]
        if sub.emp_weight.sum() == 0:
            continue
        rows.append({
            "industry_code": ss, "label": label,
            "dlog_wage": (sub.dlog_wage * sub.emp_weight).sum() / sub.emp_weight.sum(),
            "dlog_emp":  (sub.dlog_emp  * sub.emp_weight).sum() / sub.emp_weight.sum(),
        })
    return pd.DataFrame(rows)


def supersector_predictor(name: str, source: str) -> pd.DataFrame:
    """Re-z OEWS-weighted predictor at supersector."""
    oews = (pd.read_parquet(PROC / "oews_emp_industry_occ.parquet")
            .query("vintage=='2025' and naics_level=='naics3'")
            .assign(naics=lambda d: d.naics.str[:3])
            .groupby("naics", as_index=False).emp.sum())
    if source == "exante":
        ex = (pd.read_parquet(PROC / "exposure_industry_long.parquet")
              .query("measure==@name and naics_level=='naics3'")
              .merge(oews, on="naics", how="left"))
        val = "exposure_z"
    else:  # AEI
        ex = (pd.read_parquet(PROC / "exposure_aei_automation_industry.parquet")
              .query("release==@LATEST_AEI and naics_level=='naics3'")
              .merge(oews, on="naics", how="left"))
        val = "auto_share_z"
    ex["naics2"] = ex.naics.str[:2]
    rows = []
    for ss, (n2s, label) in SUPERSECTOR_NAICS2.items():
        sub = ex[ex.naics2.isin(n2s)].dropna(subset=[val, "emp"])
        if sub.emp.sum() == 0:
            continue
        rows.append({"industry_code": ss,
                     "p_raw": (sub[val] * sub.emp).sum() / sub.emp.sum()})
    df = pd.DataFrame(rows)
    df["p_z"] = (df.p_raw - df.p_raw.mean()) / df.p_raw.std(ddof=0)
    return df[["industry_code", "p_z"]]


def two_panel_scatter(we_ss: pd.DataFrame, pred_ss: pd.DataFrame,
                       xlabel: str, color: str, out_path: pathlib.Path,
                       title: str):
    df = we_ss.merge(pred_ss, on="industry_code", how="inner").dropna()
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 5.0))
    panels = [("dlog_wage", r"$\Delta\log$(mean annual wage), 2018–2025"),
              ("dlog_emp",  r"$\Delta\log$(industry employment), 2018–2025")]
    for ax, (yvar, ylab) in zip(axes, panels):
        x = df.p_z.values
        y = df[yvar].values
        b1, b0 = np.polyfit(x, y, 1)
        r2 = float(np.corrcoef(x, y)[0, 1] ** 2)
        ax.scatter(x, y, s=58, color=color, alpha=.85,
                   edgecolor="white", linewidth=.8, zorder=3)
        xs = np.linspace(x.min() - 0.1, x.max() + 0.1, 50)
        ax.plot(xs, b0 + b1 * xs, color=color, lw=1.4, zorder=2)
        ax.axhline(0, color="0.8", lw=.8, zorder=1)
        for xi, yi, lab in zip(x, y, df.label.values):
            ax.annotate(lab, (xi, yi), xytext=(5, 5),
                        textcoords="offset points", fontsize=8.0, color="0.25")
        ax.set_xlabel(xlabel, fontsize=10)
        ax.set_ylabel(ylab, fontsize=10)
        ax.set_title(f"slope = {b1:+.3f},  R² = {r2:.2f},  n = {len(df)}",
                     fontsize=10)
        _strip(ax)
    fig.suptitle(title, fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  -> {out_path.relative_to(ROOT)}")


def main():
    print("Phase 8 — wage and headcount channel by AI exposure\n")
    we = industry_wage_emp()
    print(f"OEWS NAICS-3 panel: {len(we)} industries with 2018+2025 wage+emp")

    # NAICS-3 slope table (full battery for the back-pocket / appendix)
    preds = predictors_naics3()
    tab = naics3_slopes(we, preds)
    tab.to_csv(TABS / "phase8_wage_emp_slopes.csv", index=False)
    print("\nNAICS-3 slopes (Δlog wage, Δlog emp) vs each predictor:")
    print(tab.pivot_table(index="predictor", columns="outcome",
                          values=["slope", "r2"]).to_string())

    # Supersector scatters
    we_ss = supersector_aggregate(we)
    print(f"\nSupersector panel: {len(we_ss)} sectors")

    two_panel_scatter(
        we_ss, supersector_predictor("AIOE", "exante"),
        xlabel="AIOE exposure (z), OEWS-2025-emp-weighted",
        color=COLOR_S01,
        out_path=FIGS / "phase8_wage_emp_AIOE.png",
        title="AI-capability exposure: wage growth vs headcount change "
              "by supersector (2018–2025)")
    two_panel_scatter(
        we_ss, supersector_predictor("", "aei"),
        xlabel="AEI automation share (z), OEWS-2025-emp-weighted",
        color=COLOR_S05,
        out_path=FIGS / "phase8_wage_emp_AEI.png",
        title="Realised AI substitution: wage growth vs headcount change "
              "by supersector (2018–2025)")


if __name__ == "__main__":
    main()
