"""R&R-3 — event-study plots for the headline BED panel results.

Per referee Revision 2: pull pre-trend visualisation into the main text.
The placebo result (R&R-2) showed that the post-o3 'losses' coefficient is
the largest in a longer post-ChatGPT trajectory; an event study around
ChatGPT (Nov 2022 ≈ 2022Q4) is the natural visualisation because the
post-ChatGPT window is far longer than the post-o3 window.

The headline visualisation is a 2×2 panel:

  AIOE × log(gains)   |   AIOE × log(losses)
  Webb × log(gains)   |   SML  × log(gains)

Top row shows the AI-capability gains-vs-losses *asymmetry* that the
placebo test exposed; bottom row shows the displacement-construct
negative-gains signal. Reference period = four quarters immediately
pre-ChatGPT. Standard errors clustered by NAICS-3.

Spec for each panel:
  log Y_it = α_i + γ_t + Σ_{k≠ref} β_k · E_i · 1[event_qtr_t = k] + ε,
estimated via OLS with dummy interactions (FWL not needed here because
we want quarter-by-quarter coefficients with their own SEs).
"""

from __future__ import annotations

import pathlib
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = pathlib.Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
FIGS = ROOT / "paper" / "figures"

CHATGPT_Q = pd.Period("2022Q4", freq="Q")  # event-time 0
O3_QOFF = (pd.Period("2025Q2", freq="Q") - CHATGPT_Q).n  # = 10
START = pd.Timestamp("2018-01-01")

# Reference period = 2018Q1–2019Q4 (event-time −19 to −12), the clean
# pre-pandemic baseline. Pandemic (2020Q1–2021Q4 = event-time −11 to −4)
# is shown but should be read as industry-differential pandemic noise that
# the month FE cannot absorb in interaction terms. Window covers full
# panel from 2018Q1 (= −19) through 2025Q3 (= +11).
PRE_LO, PRE_HI = -19, -12     # pre-pandemic reference
WIN_LO, WIN_HI = -19, 11
PANDEMIC_LO, PANDEMIC_HI = -11, -4   # for annotation only


def _panel():
    """Build the BED-NAICS-3 event-study panel covering 2018Q1–2025Q3."""
    b = pd.read_parquet(PROC / "bed_industry_quarterly.parquet")
    b = b[(b.naics_level == "naics3") & (b.seasonal == "U")
          & (b.date >= START)].copy()
    n3 = b[b.measure.isin(["gross_job_gains", "gross_job_losses"])]
    w = n3.pivot_table(index=["naics3", "date"], columns="measure",
                       values="value").reset_index()
    w["churn"] = w.gross_job_gains + w.gross_job_losses
    for c in ["gross_job_gains", "gross_job_losses", "churn"]:
        w[f"log_{c}"] = np.log(w[c].where(w[c] > 0))
    w["yq"] = w.date.dt.to_period("Q")
    w["event_q"] = (w.yq - CHATGPT_Q).apply(lambda p: p.n)
    w["yq_str"] = w.yq.astype(str)
    ex = (pd.read_parquet(PROC / "exposure_industry_long.parquet")
          .query("naics_level=='naics3'")
          .pivot_table(index="naics", columns="measure", values="exposure_z")
          .reset_index().rename(columns={"naics": "naics3"}))
    return w.merge(ex, on="naics3", how="left")


def event_study(d, measure, outcome):
    s = d.dropna(subset=[outcome, measure]).copy()
    s = s[s.event_q.between(WIN_LO, WIN_HI)].copy()
    s["E"] = s[measure]
    # bins to estimate (exclude the 2018Q1–2019Q4 pre-pandemic reference,
    # event-time PRE_LO..PRE_HI = -19..-12; these are the omitted category)
    bins = sorted(int(b) for b in s.event_q.unique()
                  if not (PRE_LO <= b <= PRE_HI))
    nm = {b: f"k_{'m' if b < 0 else 'p'}{abs(b)}" for b in bins}  # patsy-safe
    for b in bins:
        s[nm[b]] = s.E * (s.event_q == b).astype(int)
    terms = " + ".join(nm.values())
    m = smf.ols(f"{outcome} ~ {terms} + C(naics3) + C(yq_str)", s).fit(
        cov_type="cluster", cov_kwds={"groups": s.naics3})
    rows = []
    for b in bins:
        rows.append((b, m.params[nm[b]], m.bse[nm[b]]))
    out = pd.DataFrame(rows, columns=["event_q", "beta", "se"])
    # add the reference period at β=0 for plotting continuity
    for b in range(PRE_LO, PRE_HI + 1):
        out = pd.concat([out, pd.DataFrame({"event_q": [b], "beta": [0.0],
                                              "se": [0.0]})],
                        ignore_index=True)
    return out.sort_values("event_q").reset_index(drop=True)


def figure():
    d = _panel()
    panels = [
        ("AIOE",  "log_gross_job_gains",  "AIOE × log(gross job gains)",
         "#c1666b"),
        ("AIOE",  "log_gross_job_losses", "AIOE × log(gross job losses)",
         "#9c2a2a"),
        ("Webb_AI", "log_gross_job_gains", "Webb × log(gross job gains)",
         "#1b4965"),
        ("SML",     "log_gross_job_gains", "SML × log(gross job gains)",
         "#5fa8d3"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(12, 7), sharex=True)
    for ax, (meas_short, outcome, title, color) in zip(axes.flat, panels):
        meas = {"AIOE": "AIOE", "Webb_AI": "Webb_AI", "SML": "SML",
                "Eloundou_GPT": "Eloundou_GPT",
                "AIIE_published": "AIIE_published"}[meas_short]
        es = event_study(d, meas, outcome)
        ax.errorbar(es.event_q, es.beta, yerr=1.96 * es.se, fmt="o-",
                    color=color, ecolor=color, capsize=3, ms=4, lw=1.2)
        # shade pandemic window
        ax.axvspan(PANDEMIC_LO - 0.5, PANDEMIC_HI + 0.5, color="0.92",
                   zorder=0)
        ax.axhline(0, color="0.7", lw=.8)
        ax.axvline(-0.5, color="0.4", lw=.9, ls="--", alpha=.7)
        ax.axvline(O3_QOFF - 0.5, color="0.4", lw=.9, ls=":", alpha=.7)
        ymax = ax.get_ylim()[1]
        ax.text(-0.4, ymax * 0.92, "ChatGPT", color="0.4", fontsize=8,
                va="top")
        ax.text(O3_QOFF - 0.4, ymax * 0.92, "o3", color="0.4", fontsize=8,
                va="top")
        ax.text((PANDEMIC_LO + PANDEMIC_HI) / 2, ymax * 0.92,
                "pandemic", color="0.55", fontsize=8, va="top", ha="center")
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("quarters relative to ChatGPT (Nov 2022)", fontsize=9)
        ax.set_ylabel(r"$\beta_k$", fontsize=10)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.grid(False)
    fig.suptitle("Event studies — BED panel TWFE, NAICS-3 (n=75)\n"
                 "event time = quarters relative to ChatGPT; reference = "
                 "2018Q1–2019Q4 (event time −19 to −12); pandemic shaded",
                 fontsize=10.5)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    out = FIGS / "phase7_event_studies_bed.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print(f"figure -> {out.relative_to(ROOT)}")


if __name__ == "__main__":
    print("R&R-3 — event-study plots for BED panel TWFE:")
    figure()
