"""Build the two paper figures referenced in the outline but not yet drawn:

  F5  paper/figures/phase6b_panel_coefplot_naics3.png
      Central exhibit. BED panel-TWFE β with WCB-implied 95% interval bars
      (wcb_crit · cluster SE), by (measure × break × outcome) at NAICS-3.
      Colour-coded by WCB p-value so the four-channel separation of §7 is
      visible at a glance.

  F7  paper/figures/phase6_estab_births_supersector.png
      Supersector scatter: AIOE exposure z (OEWS-weighted) vs Δlog(estab
      births) 2024–25 vs 2018–19. Labelled points, fit line, slope + R².

Both follow the project's publication style: no gridlines, one consistent
palette, transparent backgrounds, axes on the bottom-left only.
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
TABS = ROOT / "paper" / "tables"
FIGS = ROOT / "paper" / "figures"
FIGS.mkdir(parents=True, exist_ok=True)

# Project palette (matches Phase 4 figures)
COLOR_NS  = "#888888"   # not significant (p_wcb > 0.10)
COLOR_M10 = "#5e7da4"   # marginal (.05 < p_wcb ≤ .10)
COLOR_S05 = "#1b4965"   # significant (.01 < p_wcb ≤ .05)
COLOR_S01 = "#9c2a2a"   # highly significant (p_wcb ≤ .01)

MEASURES = ["AIIE", "AIOE", "Eloundou", "SML", "Webb"]


def _sig_color(p):
    if p <= 0.01: return COLOR_S01
    if p <= 0.05: return COLOR_S05
    if p <= 0.10: return COLOR_M10
    return COLOR_NS


def _strip(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(False)


# ----------------------------------------------------------------------
# F5 — BED panel-TWFE coefficient plot (the central exhibit)
# ----------------------------------------------------------------------

def figure_F5():
    d = pd.read_csv(TABS / "phase6b_bed_panel_twfe.csv")
    d = d[(d["sample"] == "full") & (d["level"] == "naics3")].copy()
    outcomes = [("log_gross_job_gains", "log gross job gains"),
                ("log_gross_job_losses", "log gross job losses"),
                ("log_churn", "log churn (gains + losses)")]
    breaks = [("post_chatgpt", "post-ChatGPT (Nov 2022)"),
              ("post_o3",     "post-o3 (Apr 2025)")]

    fig, axes = plt.subplots(2, 3, figsize=(12.6, 6.6), sharex=True,
                             sharey=True)
    # error bars are WCB-implied 95% intervals (wcb_crit · cluster SE)
    xmax = (d.beta.abs() + d.wcb_crit * d.se).max() * 1.05
    y_pos = np.arange(len(MEASURES))[::-1]   # AIIE on top

    for r, (brk, brk_lab) in enumerate(breaks):
        for cc, (out, out_lab) in enumerate(outcomes):
            ax = axes[r, cc]
            sub = (d[(d["break"] == brk) & (d["outcome"] == out)]
                   .set_index("measure").reindex(MEASURES))
            for yi, (_, row) in zip(y_pos, sub.iterrows()):
                col = _sig_color(row.p_wcb)
                ax.errorbar(row.beta, yi, xerr=row.wcb_crit * row.se,
                            fmt="none", ecolor=col, capsize=3, elinewidth=1.2)
                ax.scatter(row.beta, yi, c=col, s=42, zorder=3,
                           edgecolor="white", linewidth=.7)
            ax.axvline(0, color="0.7", lw=.8, zorder=1)
            ax.set_xlim(-xmax, xmax)
            ax.set_yticks(y_pos)
            ax.set_yticklabels(MEASURES, fontsize=9)
            if r == 0:
                ax.set_title(out_lab, fontsize=10)
            if r == 1:
                ax.set_xlabel(r"$\beta$ (exposure z $\times$ post)",
                              fontsize=9)
            if cc == 0:
                ax.set_ylabel(brk_lab, fontsize=10.5, weight="bold",
                              labelpad=12)
            _strip(ax)

    # legend
    from matplotlib.lines import Line2D
    leg = [Line2D([0], [0], marker="o", color="w", markerfacecolor=c,
                  markersize=8, label=l)
           for c, l in [(COLOR_S01, "p_wcb ≤ 0.01"),
                        (COLOR_S05, "0.01 < p_wcb ≤ 0.05"),
                        (COLOR_M10, "0.05 < p_wcb ≤ 0.10"),
                        (COLOR_NS, "p_wcb > 0.10")]]
    fig.legend(handles=leg, loc="lower center", ncol=4, frameon=False,
               fontsize=9, bbox_to_anchor=(0.5, -0.01))
    fig.suptitle("BED panel TWFE: differential post-AI dynamism by industry "
                 "exposure (NAICS-3 BED panel; 75 industries; estimation "
                 "clusters 72, or 67 for AIIE)", fontsize=10.5)
    fig.tight_layout(rect=(0.02, 0.06, 1, 0.95))
    out = FIGS / "phase6b_panel_coefplot_naics3.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print(f"  F5 -> {out.relative_to(ROOT)}")


# ----------------------------------------------------------------------
# F7 — Supersector estab births vs AI-capability exposure
# ----------------------------------------------------------------------

# Same mapping used in phase6_dynamism.py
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


def _ss_exposure_aioe() -> pd.DataFrame:
    """OEWS-emp-weighted AIOE exposure z at BLS supersector, then re-z."""
    oews = (pd.read_parquet(PROC / "oews_emp_industry_occ.parquet")
            .query("vintage=='2025' and naics_level=='naics3'")
            .assign(naics=lambda d: d.naics.str[:3])
            .groupby("naics", as_index=False).emp.sum())
    ex = (pd.read_parquet(PROC / "exposure_industry_long.parquet")
          .query("measure=='AIOE' and naics_level=='naics3'")
          .merge(oews, on="naics", how="left"))
    ex["naics2"] = ex.naics.str[:2]
    rows = []
    for ss, (n2s, label) in SUPERSECTOR_NAICS2.items():
        sub = ex[ex.naics2.isin(n2s)].dropna(subset=["exposure_z", "emp"])
        if sub.emp.sum() == 0:
            continue
        rows.append({"industry_code": ss, "label": label,
                     "aioe_z_raw": (sub.exposure_z * sub.emp).sum()
                                   / sub.emp.sum()})
    df = pd.DataFrame(rows)
    df["aioe_z"] = (df.aioe_z_raw - df.aioe_z_raw.mean()) / df.aioe_z_raw.std(ddof=0)
    return df


def _ss_dlog_births() -> pd.DataFrame:
    bed = pd.read_parquet(PROC / "bed_industry_quarterly.parquet")
    b = bed[(bed.naics_level == "supersector") & (bed.seasonal == "U")
            & (bed.measure == "estab_births")].copy()
    b["v"] = pd.to_numeric(b.value, errors="coerce")
    b = b[b.v > 0]
    b["yr"] = b.date.dt.year
    pre = b[b.yr.between(2018, 2019)].groupby("industry_code").v.mean()
    pos = b[b.yr.between(2024, 2025)].groupby("industry_code").v.mean()
    d = (np.log(pos) - np.log(pre)).rename("dlog_births").reset_index()
    return d.dropna()


def figure_F7():
    df = _ss_exposure_aioe().merge(_ss_dlog_births(), on="industry_code",
                                   how="inner").dropna()
    x, y = df.aioe_z.values, df.dlog_births.values
    b1, b0 = np.polyfit(x, y, 1)
    r2 = float(np.corrcoef(x, y)[0, 1] ** 2)

    fig, ax = plt.subplots(figsize=(7.2, 5.2))
    ax.scatter(x, y, s=58, color=COLOR_S01, alpha=.85,
               edgecolor="white", linewidth=.8, zorder=3)
    xs = np.linspace(x.min() - 0.1, x.max() + 0.1, 50)
    ax.plot(xs, b0 + b1 * xs, color=COLOR_S01, lw=1.4, zorder=2)
    ax.axhline(0, color="0.8", lw=.8, zorder=1)

    # labels — offset slightly for readability
    for xi, yi, lab in zip(x, y, df.label.values):
        ax.annotate(lab, (xi, yi), xytext=(5, 5),
                    textcoords="offset points", fontsize=8.5, color="0.25")

    ax.set_xlabel("AIOE exposure (z), OEWS-2025-employment-weighted",
                  fontsize=10)
    ax.set_ylabel(r"$\Delta\log$(establishment births), "
                  r"2024–25 vs 2018–19", fontsize=10)
    ax.set_title("AI-capability exposure and supersector establishment births\n"
                 f"slope = {b1:+.3f},  R² = {r2:.2f},  n = {len(df)}",
                 fontsize=10.5)
    _strip(ax)
    fig.tight_layout()
    out = FIGS / "phase6_estab_births_supersector.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  F7 -> {out.relative_to(ROOT)}  (slope={b1:+.3f}, R²={r2:.2f})")


def _ss_aei_automation() -> pd.DataFrame:
    """OEWS-emp-weighted mean AEI automation share at BLS supersector.

    NAICS-3 AEI automation shares (averaged across the three releases) are
    rolled to supersector using OEWS-2025 NAICS-3 employment as weights —
    same construction as `_ss_exposure_aioe`. Output is re-z'd across the
    13-supersector cross-section so the slope is comparable to F7.
    """
    # Match phase6_dynamism.supersector_test exactly: latest AEI release
    # only, using the NAICS-3-standardised auto_share_z column, then re-z
    # across the 13-supersector cross-section.
    LATEST_AEI = "release_2026_03_24"
    aei = (pd.read_parquet(PROC / "exposure_aei_automation_industry.parquet")
           .query("release==@LATEST_AEI and naics_level=='naics3'"))
    oews = (pd.read_parquet(PROC / "oews_emp_industry_occ.parquet")
            .query("vintage=='2025' and naics_level=='naics3'")
            .assign(naics=lambda d: d.naics.str[:3])
            .groupby("naics", as_index=False).emp.sum())
    a = aei.merge(oews, on="naics", how="left").dropna(subset=["emp", "auto_share_z"])
    a["naics2"] = a.naics.str[:2]
    rows = []
    for ss, (n2s, label) in SUPERSECTOR_NAICS2.items():
        sub = a[a.naics2.isin(n2s)]
        if sub.emp.sum() == 0:
            continue
        rows.append({"industry_code": ss, "label": label,
                     "auto_raw": (sub.auto_share_z * sub.emp).sum() / sub.emp.sum()})
    df = pd.DataFrame(rows)
    df["auto_z"] = (df.auto_raw - df.auto_raw.mean()) / df.auto_raw.std(ddof=0)
    return df


def figure_F8():
    df = _ss_aei_automation().merge(_ss_dlog_births(), on="industry_code",
                                    how="inner").dropna()
    x, y = df.auto_z.values, df.dlog_births.values
    b1, b0 = np.polyfit(x, y, 1)
    r2 = float(np.corrcoef(x, y)[0, 1] ** 2)

    fig, ax = plt.subplots(figsize=(7.2, 5.2))
    ax.scatter(x, y, s=58, color=COLOR_S05, alpha=.85,
               edgecolor="white", linewidth=.8, zorder=3)
    xs = np.linspace(x.min() - 0.1, x.max() + 0.1, 50)
    ax.plot(xs, b0 + b1 * xs, color=COLOR_S05, lw=1.4, zorder=2)
    ax.axhline(0, color="0.8", lw=.8, zorder=1)

    for xi, yi, lab in zip(x, y, df.label.values):
        ax.annotate(lab, (xi, yi), xytext=(5, 5),
                    textcoords="offset points", fontsize=8.5, color="0.25")

    ax.set_xlabel("AEI automation share (z), OEWS-2025-employment-weighted",
                  fontsize=10)
    ax.set_ylabel(r"$\Delta\log$(establishment births), "
                  r"2024–25 vs 2018–19", fontsize=10)
    ax.set_title("Realised AEI automation and supersector establishment births\n"
                 f"slope = {b1:+.3f},  R² = {r2:.2f},  n = {len(df)}",
                 fontsize=10.5)
    _strip(ax)
    fig.tight_layout()
    out = FIGS / "phase6_estab_births_supersector_aei.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  F8 -> {out.relative_to(ROOT)}  (slope={b1:+.3f}, R²={r2:.2f})")


# ----------------------------------------------------------------------
# F-entry — Entry-margin null is invariant to outcome choice
# ----------------------------------------------------------------------

def figure_entry_null_outcomes():
    """Coefficient grid: 4 exposure measures x 3 BFS outcomes at post-o3."""
    d = pd.read_csv(TABS / "phase4c_outcome_robustness.csv")
    d = d[d["break"] == "post_o3"].copy()
    outcomes = [("log_BA",      "BA  (total applications)"),
                ("log_HBA",     "HBA  (high-propensity)"),
                ("log_PBF4Q",   "PBF4Q  (projected formations)")]
    measures = ["AIOE", "Eloundou", "AIIE", "SML", "Webb"]

    fig, axes = plt.subplots(1, 3, figsize=(11.5, 4.0), sharex=True,
                             sharey=True)
    # error bars are WCB-implied 95% intervals (wcb_crit · cluster SE)
    xmax = (d.beta.abs() + d.wcb_crit * d.se).max() * 1.05
    y_pos = np.arange(len(measures))[::-1]

    for cc, (out, out_lab) in enumerate(outcomes):
        ax = axes[cc]
        sub = (d[d.outcome == out].set_index("measure").reindex(measures))
        for yi, (_, row) in zip(y_pos, sub.iterrows()):
            col = _sig_color(row.p_wcb)
            ax.errorbar(row.beta, yi, xerr=row.wcb_crit * row.se, fmt="none",
                        ecolor=col, capsize=3, elinewidth=1.2)
            ax.scatter(row.beta, yi, c=col, s=42, zorder=3,
                       edgecolor="white", linewidth=.7)
        ax.axvline(0, color="0.7", lw=.8, zorder=1)
        ax.set_xlim(-xmax, xmax)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(measures, fontsize=9)
        ax.set_title(out_lab, fontsize=10)
        ax.set_xlabel(r"$\beta$ (exposure z $\times$ post-o3)",
                      fontsize=9)
        _strip(ax)

    from matplotlib.lines import Line2D
    leg = [Line2D([0], [0], marker="o", color="w", markerfacecolor=c,
                  markersize=8, label=l)
           for c, l in [(COLOR_S01, "p_wcb ≤ 0.01"),
                        (COLOR_S05, "0.01 < p_wcb ≤ 0.05"),
                        (COLOR_M10, "0.05 < p_wcb ≤ 0.10"),
                        (COLOR_NS, "p_wcb > 0.10")]]
    fig.legend(handles=leg, loc="lower center", ncol=4, frameon=False,
               fontsize=9, bbox_to_anchor=(0.5, -0.04))
    fig.suptitle("Entry-margin null is invariant to outcome choice "
                 "(sector-level TWFE, n=19, post-o3)", fontsize=11)
    fig.tight_layout(rect=(0.02, 0.06, 1, 0.95))
    out = FIGS / "phase4c_entry_null_outcomes.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  F-entry -> {out.relative_to(ROOT)}")


# ----------------------------------------------------------------------
# F-draft3 — Capability vs realized AEI automation, supersector scatter
# ----------------------------------------------------------------------

def figure_cap_vs_sub_supersector():
    """Side-by-side: AIOE vs dlog(estab births), AEI auto vs same."""
    df_cap = (_ss_exposure_aioe()
              .merge(_ss_dlog_births(), on="industry_code", how="inner")
              .dropna())
    df_sub = (_ss_aei_automation()
              .merge(_ss_dlog_births(), on="industry_code", how="inner")
              .dropna())

    fig, axes = plt.subplots(1, 2, figsize=(12.8, 5.2), sharey=True)

    for ax, df, xcol, color, xlabel, title in [
        (axes[0], df_cap, "aioe_z", COLOR_S01,
         "AIOE capability exposure (z), OEWS-weighted",
         "Capability-based exposure"),
        (axes[1], df_sub, "auto_z", COLOR_S05,
         "AEI automation share (z), OEWS-weighted",
         "Realized AEI automation share"),
    ]:
        x, y = df[xcol].values, df.dlog_births.values
        b1, b0 = np.polyfit(x, y, 1)
        r2 = float(np.corrcoef(x, y)[0, 1] ** 2)
        ax.scatter(x, y, s=58, color=color, alpha=.85,
                   edgecolor="white", linewidth=.8, zorder=3)
        xs = np.linspace(x.min() - 0.1, x.max() + 0.1, 50)
        ax.plot(xs, b0 + b1 * xs, color=color, lw=1.4, zorder=2)
        ax.axhline(0, color="0.8", lw=.8, zorder=1)
        for xi, yi, lab in zip(x, y, df.label.values):
            ax.annotate(lab, (xi, yi), xytext=(5, 5),
                        textcoords="offset points", fontsize=8.0,
                        color="0.25")
        ax.set_xlabel(xlabel, fontsize=10)
        ax.set_title(f"{title}\nslope = {b1:+.3f},  "
                     f"R² = {r2:.2f},  n = {len(df)}",
                     fontsize=10.5)
        _strip(ax)

    axes[0].set_ylabel(r"$\Delta\log$(establishment births), "
                       r"2024-25 vs 2018-19", fontsize=10)
    fig.suptitle("Capability exposure and the realized AEI automation share "
                 "point opposite ways on supersector establishment births",
                 fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    out = FIGS / "draft3_capability_vs_automation_supersector.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  F-draft3 -> {out.relative_to(ROOT)}")


if __name__ == "__main__":
    print("Building paper figures F5 + F7 + F8 + draft3 additions:")
    figure_F5()
    figure_F7()
    figure_F8()
    figure_entry_null_outcomes()
    figure_cap_vs_sub_supersector()
    print("Done.")
