"""Phase 5 — does AEI task-substitution associate with firm-formation dynamism?

Regressor: AEI automation-share z (Feb-2026), built in build_aei_automation.py.
Outcomes (formation side only — exit/reallocation needs BLS BED, not held):

  A. NAICS-3 (power, ~80 industries): Δlog(BA) 2024–25 vs 2018–19 from the
     national weekly NAICS-3 BFS. Also: does substitution add beyond raw AEI
     usage intensity?
  B. Sector (richer outcomes, 19): Δ of log(HBA), log(BF 4q formations),
     log(projected formations PBF4Q), and time-to-formation DUR4Q
     (negative = faster = more dynamic), clean 2018–19 → 2023–24 windows.

Exploratory; AEI automation is 3 snapshots and global-pooled at task level
(see build_aei_automation.py). Read as suggestive, not causal.
"""

from __future__ import annotations

import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from phase4_lib import FIGS, TABS, PROC
from build_industry_exposure import OEWS_SECTOR_TO_BFS

LATEST = "release_2026_03_24"


def _z(s):
    return (s - s.mean()) / s.std(ddof=0)


def _slope_r2(x, y):
    b1, b0 = np.polyfit(x, y, 1)
    r2 = np.corrcoef(x, y)[0, 1] ** 2
    return b1, b0, r2


def naics3_test():
    auto = pd.read_parquet(PROC / "exposure_aei_automation_industry.parquet")
    use = pd.read_parquet(PROC / "exposure_aei_usage_industry.parquet")
    a = (auto[(auto.release == LATEST) & (auto.naics_level == "naics3")]
         [["naics", "auto_share_z"]])
    u = (use[(use.release == LATEST) & (use.naics_level == "naics3")]
         [["naics", "usage_z"]])

    # Consume the Phase 4b monthly-sum panel (built by build_panel_naics3.py)
    # so the Δlog(BA) cross-section is the same estimand as the panel TWFE.
    m = pd.read_parquet(PROC / "bfs_naics3_month_with_exposure.parquet").copy()
    m["n3"] = m.naics3.astype(str).str.strip()
    m = m[m.n3.str.fullmatch(r"\d{3}")]
    m["yr"] = m.date.dt.year
    # monthly MEANS (not sums): the post window's 2025 tail is partial, so a
    # sum would conflate Δlog(BA) with the number of months covered.
    pre = m[m.yr.between(2018, 2019)].groupby("n3").ba_sum.mean()
    post = m[m.yr.between(2024, 2025)].groupby("n3").ba_sum.mean()
    d = (np.log(post.where(post > 0)) - np.log(pre.where(pre > 0))) \
        .rename("d_logba").reset_index()
    d = d.merge(a, left_on="n3", right_on="naics").merge(
        u, on="naics", how="left").dropna(subset=["d_logba", "auto_share_z"])

    out = {}
    for col in ["auto_share_z", "usage_z"]:
        s = d[[col, "d_logba"]].dropna()
        b1, b0, r2 = _slope_r2(s[col].values, s.d_logba.values)
        out[col] = (b1, r2, len(s))
    # joint: does substitution survive controlling for usage?
    import statsmodels.formula.api as smf
    j = smf.ols("d_logba ~ auto_share_z + usage_z", d.dropna()).fit()
    return d, out, j


def sector_test():
    p = pd.read_parquet(PROC / "bfs_national_with_exposure.parquet")
    p = p[(p.sa == "U") & (p.naics_sector != "NONAICS")].copy()
    p["yr"] = p.date.dt.year
    auto = pd.read_parquet(PROC / "exposure_aei_automation_industry.parquet")
    a = auto[(auto.release == LATEST) & (auto.naics_level == "sector")].copy()
    a["naics_sector"] = a.naics.map(OEWS_SECTOR_TO_BFS)
    a = a.dropna(subset=["naics_sector"])[["naics_sector", "auto_share_z"]]

    rows = []
    specs = {"log_HBA": ("BA_HBA", True), "log_BF4Q": ("BF_BF4Q", True),
             "log_PBF4Q": ("BF_PBF4Q", True), "DUR4Q_days": ("BF_DUR4Q", False)}
    for name, (col, logit) in specs.items():
        p["v"] = pd.to_numeric(p[col], errors="coerce")
        pre = p[p.yr.between(2018, 2019)].groupby("naics_sector").v.mean()
        pos = p[p.yr.between(2023, 2024)].groupby("naics_sector").v.mean()
        delta = ((np.log(pos) - np.log(pre)) if logit else (pos - pre))
        delta = delta.replace([np.inf, -np.inf], np.nan)
        m = delta.rename("d").reset_index().merge(a, on="naics_sector").dropna()
        if len(m) < 5:  # e.g. DUR4Q has no 2018–19 coverage
            rows.append({"outcome": name, "slope_vs_auto": np.nan,
                         "r2": np.nan, "n": len(m)})
            continue
        b1, _, r2 = _slope_r2(m.auto_share_z.values, m.d.values)
        rows.append({"outcome": name, "slope_vs_auto": round(b1, 4),
                     "r2": round(r2, 3), "n": len(m)})
    return pd.DataFrame(rows)


def main():
    d, out, j = naics3_test()
    print("A. NAICS-3 (n=%d) — Δlog(BA) 2024–25 vs 2018–19:" % out["auto_share_z"][2])
    print(f"   vs AEI automation-share z : slope={out['auto_share_z'][0]:+.4f}"
          f"  R²={out['auto_share_z'][1]:.3f}")
    print(f"   vs AEI total usage z      : slope={out['usage_z'][0]:+.4f}"
          f"  R²={out['usage_z'][1]:.3f}")
    print(f"   joint  Δlog(BA) ~ auto + usage : "
          f"auto β={j.params['auto_share_z']:+.4f} (p={j.pvalues['auto_share_z']:.3f}), "
          f"usage β={j.params['usage_z']:+.4f} (p={j.pvalues['usage_z']:.3f}), "
          f"R²={j.rsquared:.3f}")

    st = sector_test()
    print("\nB. Sector (n≈19) — Δ pre→post vs AEI automation-share z:")
    print(st.to_string(index=False))
    st.to_csv(TABS / "phase5_substitution_sector.csv", index=False)

    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    s = d.dropna(subset=["auto_share_z", "d_logba"])
    b1, b0, r2 = _slope_r2(s.auto_share_z.values, s.d_logba.values)
    ax.scatter(s.auto_share_z, s.d_logba, s=26, color="#6a994e",
               alpha=.8, edgecolor="white", linewidth=.5)
    xs = np.linspace(s.auto_share_z.min(), s.auto_share_z.max(), 50)
    ax.plot(xs, b0 + b1 * xs, color="#386641", lw=1.5)
    ax.axhline(0, color="0.8", lw=.8)
    ax.set_title("Task substitution vs business-application growth\n"
                 f"NAICS-3 (slope={b1:+.3f}, R²={r2:.2f}, n={len(s)})",
                 fontsize=10)
    ax.set_xlabel("AEI automation share, z (Feb-2026)", fontsize=9)
    ax.set_ylabel("Δ log BA, 2024–25 vs 2018–19", fontsize=9)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.grid(False)
    fig.tight_layout()
    fig.savefig(FIGS / "phase5_substitution_naics3.png", dpi=200)
    print("\nfigure -> paper/figures/phase5_substitution_naics3.png; "
          "table -> paper/tables/phase5_substitution_sector.csv")


if __name__ == "__main__":
    print("Phase 5 — substitution vs firm-formation dynamism (exploratory):\n")
    main()
