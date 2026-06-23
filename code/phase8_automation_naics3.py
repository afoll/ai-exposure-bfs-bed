"""Phase 8 — powered NAICS-3 test of realized AI usage/automation vs ex-ante
capability exposure on BED gross job flows (the labor-reallocation margin).

Section 8 of the paper contrasts ex-ante capability exposure with the realized
AEI automation share (Anthropic's term; our empirical proxy for task
substitution) on establishment dynamism. The establishment-births series is
published only at BLS supersector (n=12), so that contrast is power-limited. BED
*gross job flows* (gains/losses/churn) are published at NAICS-3 — the same panel
as Section 7 (phase6b). The AEI automation (auto_share_z) and usage
(usage_z) measures are time-invariant industry z-scores available at NAICS-3, so
they enter the phase6b TWFE exactly like the ex-ante measures:
    log(Y)_it = alpha_i + gamma_t + beta*(E_i * post_t) + eps
This script adds the two AEI measures alongside the 5 ex-ante measures on the
NAICS-3 job-flow panel and reports whether the opposite-sign contrast survives
with power and wild-cluster-bootstrap inference. Outcome here is *labor flows*
(jobs), distinct from the supersector establishment-births (counts) of Fig 7.

Inference primitives copied verbatim from code/phase6b_bed_panel_twfe.py (repo
convention: each phase script carries its own copy).

Outputs:
  paper/tables/phase8_automation_naics3.csv
  paper/figures/phase8_coefplot_naics3.png
Run:  .venv/Scripts/python.exe code/phase8_automation_naics3.py
"""

from __future__ import annotations

import hashlib
import pathlib
import sys

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy.stats import norm

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = pathlib.Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
TABS = ROOT / "paper" / "tables"
FIGS = ROOT / "paper" / "figures"
TABS.mkdir(parents=True, exist_ok=True)
FIGS.mkdir(parents=True, exist_ok=True)

START = pd.Timestamp("2018-01-01")
CHATGPT = pd.Timestamp("2022-10-01")   # Q04-2022 = first post-ChatGPT quarter
O3 = pd.Timestamp("2025-04-01")        # Q02-2025 = first post-o3 quarter
LATEST_AEI = "release_2026_03_24"

# measure column -> (label, family)
MEASURE_INFO = {
    "AIIE_published": ("AIIE", "ex_ante"),
    "AIOE": ("AIOE", "ex_ante"),
    "Eloundou_GPT": ("Eloundou", "ex_ante"),
    "SML": ("SML", "ex_ante"),
    "Webb_AI": ("Webb", "ex_ante"),
    "auto_share_z": ("AEI automation", "realized"),
    "usage_z": ("AEI usage", "realized"),
}

# figure palette (matches code/build_paper_figures.py)
COLOR_CAP = "#9c2a2a"   # capability / ex-ante family (dark red)
COLOR_REAL = "#1b4965"  # realized AEI family (dark blue)


# ---------- shared inference primitives (verbatim from phase6b) ----------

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


def twfe_and_wcb(df, ind_col, outcome, measure, post, B=999, seed=20260520):
    s = df.dropna(subset=[outcome, measure]).copy()
    s["E_post"] = s[measure] * s[post]
    y_t = _within_resid(s, outcome, ind_col)
    x_t = _within_resid(s, "E_post", ind_col)
    uniq, cl_idx = np.unique(s[ind_col].values, return_inverse=True)
    n_cl = len(uniq)
    xx = float(np.dot(x_t, x_t))
    if xx == 0:
        return np.nan, np.nan, np.nan, np.nan, np.nan, len(s), n_cl
    b = float(np.dot(x_t, y_t) / xx)
    e = y_t - b * x_t
    se = _cluster_se(x_t, e, cl_idx, n_cl)
    t_obs = b / se
    p_c = 2 * (1 - norm.cdf(abs(t_obs)))
    rng = np.random.default_rng(_stable_seed(seed, ind_col, outcome,
                                             measure, post))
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


# ---------- panel build (mirrors phase6b.build_naics3_panel + AEI joins) ----------

def _ex_naics3() -> pd.DataFrame:
    """Wide NAICS-3 ex-ante exposure z-scores (5 measures)."""
    e = pd.read_parquet(PROC / "exposure_industry_long.parquet")
    return (e[e.naics_level == "naics3"]
            .pivot_table(index="naics", columns="measure", values="exposure_z")
            .reset_index().rename(columns={"naics": "naics3"}))


def _aei_naics3() -> pd.DataFrame:
    """NAICS-3 realized AEI z-scores (usage + automation), latest release."""
    a = (pd.read_parquet(PROC / "exposure_aei_automation_industry.parquet")
         .query("release == @LATEST_AEI and naics_level == 'naics3'")
         [["naics", "auto_share_z"]])
    u = (pd.read_parquet(PROC / "exposure_aei_usage_industry.parquet")
         .query("release == @LATEST_AEI and naics_level == 'naics3'")
         [["naics", "usage_z"]])
    return a.merge(u, on="naics", how="outer").rename(columns={"naics": "naics3"})


def _bed_quarterly(seasonal: str = "U") -> pd.DataFrame:
    b = pd.read_parquet(PROC / "bed_industry_quarterly.parquet")
    b = b[b.seasonal == seasonal].copy()
    b = b[b.date >= START]
    b["yq"] = b.date.dt.to_period("Q").astype(str)
    b["post_chatgpt"] = (b.date >= CHATGPT).astype(int)
    b["post_o3"] = (b.date >= O3).astype(int)
    return b


def build_naics3_panel() -> pd.DataFrame:
    b = _bed_quarterly()
    n3 = b[b.naics_level == "naics3"].copy()
    n3 = n3[n3.measure.isin(["gross_job_gains", "gross_job_losses"])]
    w = n3.pivot_table(index=["naics3", "date", "yq",
                              "post_chatgpt", "post_o3"],
                       columns="measure", values="value").reset_index()
    w["churn"] = w.gross_job_gains + w.gross_job_losses
    for c in ["gross_job_gains", "gross_job_losses", "churn"]:
        w[f"log_{c}"] = np.log(w[c].where(w[c] > 0))
    w = w.merge(_ex_naics3(), on="naics3", how="left")
    w = w.merge(_aei_naics3(), on="naics3", how="left")
    return w


def _drop_pandemic(df):
    return df[~df.date.between(pd.Timestamp("2020-01-01"),
                              pd.Timestamp("2021-12-31"))]


# ---------- figure ----------

def _strip(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(False)


OUTCOMES = ["log_gross_job_gains", "log_gross_job_losses", "log_churn"]
OUT_LABEL = {"log_gross_job_gains": "log gross job gains",
             "log_gross_job_losses": "log gross job losses",
             "log_churn": "log churn (gains+losses)"}
# usage precedes automation (project convention); AIOE/Eloundou are the
# capability comparators plotted above the two realized AEI metrics.
FIG_MEASURES = ["AIOE", "Eloundou_GPT", "usage_z", "auto_share_z"]


def figure_coefplot(tab: pd.DataFrame):
    """post-o3 beta +/- WCB-implied 95% bars (wcb_crit*se), full sample.
    A bar excludes 0 iff p_wcb <= 0.05. Capability family red; realized AEI blue."""
    d = tab[(tab["break"] == "post_o3") & (tab["sample"] == "full")
            & (tab.measure_col.isin(FIG_MEASURES))].copy()
    fig, axes = plt.subplots(1, 3, figsize=(12.6, 4.0), sharey=True)
    y_order = FIG_MEASURES[::-1]  # AIOE at top
    ypos = {m: i for i, m in enumerate(y_order)}
    for ax, outcome in zip(axes, OUTCOMES):
        sub = d[d.outcome == outcome]
        for _, r in sub.iterrows():
            y = ypos[r.measure_col]
            color = COLOR_CAP if r.family == "ex_ante" else COLOR_REAL
            half = r.wcb_crit * r.se
            ax.errorbar(r.beta, y, xerr=half, fmt="o", color=color,
                        ecolor=color, elinewidth=1.4, capsize=3, ms=6, zorder=3)
            ax.annotate(f"p={r.p_wcb:.2f}", (r.beta, y),
                        textcoords="offset points", xytext=(0, 8),
                        ha="center", fontsize=7.5, color="0.35")
        ax.axvline(0, color="0.75", lw=.9, zorder=1)
        ax.set_title(OUT_LABEL[outcome], fontsize=10.5)
        ax.set_yticks(range(len(y_order)))
        ax.set_yticklabels([MEASURE_INFO[m][0] for m in y_order])
        ax.set_xlabel(r"$\beta$ per SD of exposure (post-o3)", fontsize=9)
        _strip(ax)
    fig.suptitle("NAICS-3 BED job-flow panel TWFE, post-o3: capability exposure "
                 "(red) vs realized AEI (blue)\n"
                 "bars = WCB-implied 95% CI (exclude 0 iff $p_{wcb}\\leq.05$)",
                 fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    out = FIGS / "phase8_coefplot_naics3.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  figure -> {out}")


# ---------- run ----------

def main():
    print("Phase 8 — NAICS-3 BED job-flow TWFE: ex-ante vs realized AEI\n"
          "log(Y)_it = a_i + g_t + b*(measure x post) + eps; "
          "SE clustered by NAICS-3; p_wcb = WCB B=999 (FWL).\n")

    n3 = build_naics3_panel()
    print(f"NAICS-3 panel: {n3.shape}  industries={n3.naics3.nunique()}  "
          f"quarters={n3.yq.nunique()}")
    cov = {MEASURE_INFO[m][0]: int(n3[m].notna().groupby(n3.naics3).any().sum())
           for m in MEASURE_INFO}
    print("industries with non-missing measure:", cov, "\n")

    rows = []
    for sample_name, df in [("full", n3), ("drop_2020-21", _drop_pandemic(n3))]:
        for outcome in OUTCOMES:
            for meas, (label, family) in MEASURE_INFO.items():
                for brk in ("post_chatgpt", "post_o3"):
                    b, se, p_c, p_w, qcrit, n, n_cl = twfe_and_wcb(
                        df, "naics3", outcome, meas, brk)
                    rows.append({"sample": sample_name, "level": "naics3",
                                 "outcome": outcome, "break": brk,
                                 "family": family, "measure": label,
                                 "measure_col": meas,
                                 "beta": round(b, 4), "se": round(se, 4),
                                 "p_cluster": round(p_c, 3),
                                 "p_wcb": round(p_w, 3),
                                 "wcb_crit": round(qcrit, 3),
                                 "ci_lo": round(b - qcrit * se, 4),
                                 "ci_hi": round(b + qcrit * se, 4),
                                 "n_obs": n, "n_clusters": n_cl})
    tab = pd.DataFrame(rows)
    out_csv = TABS / "phase8_automation_naics3.csv"
    tab.to_csv(out_csv, index=False)
    print(f"  table -> {out_csv}  ({len(tab)} rows)\n")

    print("=== Headline: post-o3, full sample ===")
    h = tab[(tab["break"] == "post_o3") & (tab["sample"] == "full")
            & (tab.measure_col.isin(["AIOE", "Eloundou_GPT",
                                     "auto_share_z", "usage_z"]))]
    for outcome in OUTCOMES:
        print(f"\n{OUT_LABEL[outcome]}:")
        for _, r in h[h.outcome == outcome].iterrows():
            star = "*" if r.p_wcb <= 0.05 else " "
            print(f"  {r.measure:16s} beta={r.beta:+.4f}  se={r.se:.4f}  "
                  f"p_wcb={r.p_wcb:.3f}{star}  n_cl={r.n_clusters}")

    print("\n=== Robustness: post-o3, drop 2020-21 (AIOE vs AEI automation) ===")
    g = tab[(tab["break"] == "post_o3") & (tab["sample"] == "drop_2020-21")
            & (tab.measure_col.isin(["AIOE", "auto_share_z"]))]
    for _, r in g.iterrows():
        print(f"  {OUT_LABEL[r.outcome]:28s} {r.measure:16s} "
              f"beta={r.beta:+.4f}  p_wcb={r.p_wcb:.3f}")

    figure_coefplot(tab)
    print("\nDone.")


if __name__ == "__main__":
    main()
