"""R&R-2 — placebo breaks on the BED panel TWFE.

Per referee Major #2 / Revision 3: the headline finding is
AI-capability × post-o3 × log(losses) at NAICS-3 (β ≈ +0.065,
p_wcb < 0.01). A referee will worry that post-o3 (2025Q2) is an
ex-post-selected break date. I rerun the same TWFE design with
*fake* breaks at 2023Q2, 2023Q4, 2024Q2, 2024Q4 alongside the real
o3 (2025Q2) for all five ex-ante measures × three NAICS-3 BED
outcomes (gains, losses, churn). If the o3 coefficient is uniquely
large + uniquely significant, the result holds up; if similar
"significant" coefficients appear at the fake breaks, it's data
mining.

Same FWL + bincount-vectorised WCB machinery as Phase 4b/6b
(Rademacher, B = 999, FE residualisation). Industry + quarter FE,
SE clustered by industry.

Outputs:
  * paper/tables/phase7_placebo_breaks.csv (full battery)
  * paper/figures/phase7_placebo_breaks.png (coefficient panel,
    real vs placebo breaks for the headline outcome)
"""

from __future__ import annotations

import hashlib
import pathlib
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy.stats import norm

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = pathlib.Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
FIGS = ROOT / "paper" / "figures"
TABS = ROOT / "paper" / "tables"

MEASURES = ["AIIE_published", "AIOE", "Eloundou_GPT", "SML", "Webb_AI"]
LABEL = dict(zip(MEASURES, ["AIIE", "AIOE", "Eloundou", "SML", "Webb"]))
OUTCOMES = {"log_gross_job_gains": "log gross job gains",
            "log_gross_job_losses": "log gross job losses",
            "log_churn": "log churn (gains + losses)"}

# Real break (o3) plus four placebos, in calendar-quarter date form
BREAKS = {
    "placebo_2023Q2": pd.Timestamp("2023-04-01"),
    "placebo_2023Q4": pd.Timestamp("2023-10-01"),
    "placebo_2024Q2": pd.Timestamp("2024-04-01"),
    "placebo_2024Q4": pd.Timestamp("2024-10-01"),
    "real_o3_2025Q2": pd.Timestamp("2025-04-01"),
}

START = pd.Timestamp("2018-01-01")


def _within_resid(df, y, ind_col):
    m = smf.ols(f"{y} ~ C({ind_col}) + C(yq)", df).fit()
    return df[y].values - m.fittedvalues.values


def _cluster_se(x, e, cl_idx, n_cl):
    xx_inv = 1.0 / np.dot(x, x)
    ge = np.bincount(cl_idx, weights=x * e, minlength=n_cl)
    return float(np.sqrt(xx_inv * float(np.dot(ge, ge)) * xx_inv))


def _stable_seed(base: int, *parts: str) -> int:
    """Deterministic seed independent of PYTHONHASHSEED (reproducible WCB)."""
    h = hashlib.md5("|".join(parts).encode("utf-8")).hexdigest()
    return base + int(h[:8], 16)


def twfe_and_wcb(df, ind_col, outcome, measure, post_col,
                  B=999, seed=20260520):
    s = df.dropna(subset=[outcome, measure]).copy()
    s["E_post"] = s[measure] * s[post_col]
    y_t = _within_resid(s, outcome, ind_col)
    x_t = _within_resid(s, "E_post", ind_col)
    uniq, cl_idx = np.unique(s[ind_col].values, return_inverse=True)
    n_cl = len(uniq)
    xx = float(np.dot(x_t, x_t))
    if xx == 0:
        return (np.nan,) * 5 + (len(s), n_cl)
    b = float(np.dot(x_t, y_t) / xx)
    e = y_t - b * x_t
    se = _cluster_se(x_t, e, cl_idx, n_cl)
    t_obs = b / se
    p_c = 2 * (1 - norm.cdf(abs(t_obs)))
    rng = np.random.default_rng(_stable_seed(seed, outcome, measure, post_col))
    t_b = np.empty(B)
    for bi in range(B):
        w = rng.choice([-1.0, 1.0], size=n_cl)
        y_b = y_t * w[cl_idx]
        bb = float(np.dot(x_t, y_b) / xx)
        eb = y_b - bb * x_t
        t_b[bi] = bb / _cluster_se(x_t, eb, cl_idx, n_cl)
    p_w = float((np.abs(t_b) >= abs(t_obs)).mean())
    wcb_crit = float(np.quantile(np.abs(t_b), 0.95))
    return b, se, p_c, p_w, wcb_crit, len(s), n_cl


def build_naics3_panel():
    b = pd.read_parquet(PROC / "bed_industry_quarterly.parquet")
    b = b[(b.naics_level == "naics3") & (b.seasonal == "U")
          & (b.date >= START)]
    n3 = b[b.measure.isin(["gross_job_gains", "gross_job_losses"])].copy()
    w = n3.pivot_table(index=["naics3", "date"], columns="measure",
                       values="value").reset_index()
    w["churn"] = w.gross_job_gains + w.gross_job_losses
    for c in ["gross_job_gains", "gross_job_losses", "churn"]:
        w[f"log_{c}"] = np.log(w[c].where(w[c] > 0))
    w["yq"] = w.date.dt.to_period("Q").astype(str)
    # add post-indicators for each (real and placebo) break
    for name, t0 in BREAKS.items():
        w[f"post__{name}"] = (w.date >= t0).astype(int)
    ex = (pd.read_parquet(PROC / "exposure_industry_long.parquet")
          .query("naics_level=='naics3'")
          .pivot_table(index="naics", columns="measure", values="exposure_z")
          .reset_index().rename(columns={"naics": "naics3"}))
    return w.merge(ex, on="naics3", how="left")


def main():
    print("R&R-2 — Placebo break tests on BED panel TWFE\n"
          "Headline outcome: log(losses) × AI-capability, NAICS-3, post-o3.\n"
          "Comparing the real o3 break (2025Q2) against placebos at\n"
          "2023Q2, 2023Q4, 2024Q2, 2024Q4. SE clustered by NAICS-3,\n"
          "WCB Rademacher B=999, FWL.\n")
    d = build_naics3_panel()
    print(f"Panel: {d.shape}, industries={d.naics3.nunique()}, "
          f"quarters={d.yq.nunique()}\n")

    rows = []
    for outcome in OUTCOMES:
        for meas in MEASURES:
            for brk_name in BREAKS:
                b, se, p_c, p_w, qcrit, n, ncl = twfe_and_wcb(
                    d, "naics3", outcome, meas, f"post__{brk_name}")
                rows.append({"outcome": outcome, "measure": LABEL[meas],
                             "break": brk_name,
                             "beta": round(b, 4), "se": round(se, 4),
                             "p_cluster": round(p_c, 3),
                             "p_wcb": round(p_w, 3),
                             "wcb_crit": round(qcrit, 3),
                             "ci_lo": round(b - qcrit * se, 4),
                             "ci_hi": round(b + qcrit * se, 4),
                             "n_obs": n, "n_clusters": ncl})
    tab = pd.DataFrame(rows)
    tab.to_csv(TABS / "phase7_placebo_breaks.csv", index=False)

    # Print compact summary: headline outcome log_losses, all measures × breaks
    print("=== Headline: β on log(losses), NAICS-3, all measures × breaks ===")
    headline = (tab[tab.outcome == "log_gross_job_losses"]
                .pivot_table(index="measure", columns="break",
                             values=["beta", "p_wcb"]))
    print(headline.to_string())

    print("\n=== Headline: β on log(churn), NAICS-3 ===")
    print((tab[tab.outcome == "log_churn"]
           .pivot_table(index="measure", columns="break",
                        values=["beta", "p_wcb"])).to_string())

    # Figure: TWO-panel coefficient plot — gains (top) and losses (bottom).
    # The headline revealed by the placebos is the gains-vs-losses
    # asymmetry at the real o3, not the losses level alone.
    # x-axis = the five ex-ante measures; within each measure, the five
    # break dates are plotted as a left-to-right time series, so the
    # post-ChatGPT trajectory at a given measure reads as a single
    # connected sweep with the real o3 emphasised at the right edge.
    measures_order = ["AIIE", "AIOE", "Eloundou", "SML", "Webb"]
    breaks_order = list(BREAKS.keys())
    break_labels = ["2023Q2", "2023Q4", "2024Q2", "2024Q4", "2025Q2\n(o3)"]
    # Cool-to-warm ramp over time; real o3 in saturated red to stand out.
    break_colors = ["#cfd8dc", "#90a4ae", "#607d8b", "#37474f", "#c0392b"]
    x_pos = np.arange(len(measures_order))
    width = 0.16
    panels = [("log_gross_job_gains", r"$\beta$ on log(gross job gains)"),
              ("log_gross_job_losses", r"$\beta$ on log(gross job losses)")]
    fig, axes = plt.subplots(2, 1, figsize=(10, 7.6), sharex=True)
    for ax, (outcome, ylab) in zip(axes, panels):
        for j, brk in enumerate(breaks_order):
            betas, errs = [], []
            for meas in measures_order:
                row = tab[(tab.outcome == outcome) & (tab.measure == meas)
                          & (tab["break"] == brk)]
                betas.append(row.beta.values[0] if len(row) else np.nan)
                # WCB-implied half-width = wcb_crit · cluster SE
                errs.append(row.wcb_crit.values[0] * row.se.values[0]
                            if len(row) else np.nan)
            pos = x_pos + (j - 2) * width
            col = break_colors[j]
            is_real = (brk == "real_o3_2025Q2")
            ax.errorbar(pos, betas, yerr=np.array(errs),
                        fmt="o", color=col, ecolor=col, capsize=3,
                        lw=1.4 if is_real else 1.0,
                        ms=6 if is_real else 5,
                        mec="black" if is_real else col,
                        mew=0.6 if is_real else 0,
                        label=break_labels[j] if outcome == panels[0][0] else None)
        ax.axhline(0, color="0.7", lw=.8)
        for k in range(1, len(measures_order)):
            ax.axvline(k - 0.5, color="0.85", lw=0.6)
        ax.set_ylabel(ylab, fontsize=10)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.grid(False)
    axes[1].set_xticks(x_pos)
    axes[1].set_xticklabels(measures_order, fontsize=10)
    fig.suptitle("Placebo break tests — BED panel TWFE (NAICS-3 BED panel; "
                 "75 industries; estimation clusters 72, or 67 for AIIE)\n"
                 "by ex-ante measure; within each measure, four pre-o3 "
                 "placebos and the real o3 break (2025Q2) over time",
                 fontsize=10.5)
    fig.legend(loc="lower center", ncol=5, frameon=False, fontsize=9,
               bbox_to_anchor=(0.5, -0.01), title="break date",
               title_fontsize=9)
    fig.tight_layout(rect=(0, 0.05, 1, 0.96))
    fig.savefig(FIGS / "phase7_placebo_breaks.png", dpi=200)
    plt.close(fig)
    print(f"\ntable -> paper/tables/phase7_placebo_breaks.csv")
    print(f"figure -> paper/figures/phase7_placebo_breaks.png")


if __name__ == "__main__":
    main()
