"""Phase 6b — BED panel TWFE (parallels Phase 4b on the creative-destruction
side; the symmetric-design referee fix).

Spec mirrors Phase 4b exactly:
  log(Y)_it = α_i + γ_t + β·(exposure_i · post_t) + ε
  industry FE α_i + quarter FE γ_t; SE clustered by industry;
  wild-cluster bootstrap (Rademacher, B=999) via Frisch–Waugh–Lovell
  projection + bincount-vectorised cluster SE.

Two industry levels (BLS-disclosure-driven):
  * NAICS-3 (≈75 industries; job-flow components only — gross gains, gross
    losses, churn = gains+losses)
  * BLS supersector (n=13; all four series incl. establishment births and
    deaths)

Predictors: the 5 ex-ante measures (AIOE / AIIE / Eloundou / SML / Webb).
AEI usage and substitution are cross-sectional snapshots (3 releases); they
appear in the Phase-6 cross-sectional file but not here — panel TWFE is for
time-invariant predictors only.

Robustness: drop-2020Q1–2021Q4 column (matches Phase 4b).
"""

from __future__ import annotations

import hashlib
import pathlib
import sys

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy.stats import norm

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = pathlib.Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
TABS = ROOT / "paper" / "tables"

MEASURES = ["AIIE_published", "AIOE", "Eloundou_GPT", "SML", "Webb_AI"]
LABEL = dict(zip(MEASURES, ["AIIE", "AIOE", "Eloundou", "SML", "Webb"]))

# BLS supersector code -> set of NAICS-2 prefixes (mirrors phase6_dynamism)
SUPERSECTOR_NAICS2 = {
    "100010": ["11", "21"], "100020": ["23"], "100030": ["31", "32", "33"],
    "200010": ["42"], "200020": ["44", "45"], "200030": ["48", "49"],
    "200040": ["22"], "200050": ["51"], "200060": ["52", "53"],
    "200070": ["54", "55", "56"], "200080": ["61", "62"],
    "200090": ["71", "72"], "200100": ["81"],
}

START = pd.Timestamp("2018-01-01")
CHATGPT = pd.Timestamp("2022-10-01")   # Q04-2022 = first post-ChatGPT quarter
O3 = pd.Timestamp("2025-04-01")        # Q02-2025 = first post-o3 quarter


# ---------- shared inference primitives (identical to Phase 4b) ----------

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
    # WCB-implied 95% interval: β ± wcb_crit·SE excludes 0 iff p_wcb <= .05
    wcb_crit = float(np.quantile(np.abs(t_b), 0.95))
    return b, se, p_c, p_w, wcb_crit, len(s), n_cl


# ---------- BED panel + exposure joins ----------

def _ex_naics3() -> pd.DataFrame:
    """Wide NAICS-3 exposure z-scores (5 ex-ante measures)."""
    e = pd.read_parquet(PROC / "exposure_industry_long.parquet")
    w = (e[e.naics_level == "naics3"]
         .pivot_table(index="naics", columns="measure", values="exposure_z")
         .reset_index().rename(columns={"naics": "naics3"}))
    return w


def _ex_supersector() -> pd.DataFrame:
    """OEWS-2025-emp-weighted aggregation of NAICS-3 exposure -> 13 BLS
    supersectors; re-standardised within the 13-supersector cross-section
    (mirrors phase6_dynamism's emp-weighted recipe)."""
    oews = (pd.read_parquet(PROC / "oews_emp_industry_occ.parquet")
            .query("vintage=='2025' and naics_level=='naics3'")
            .assign(naics=lambda d: d.naics.str[:3])
            .groupby("naics", as_index=False).emp.sum())
    ex = (pd.read_parquet(PROC / "exposure_industry_long.parquet")
            .query("naics_level=='naics3'")
            .merge(oews, on="naics", how="left"))
    ex["naics2"] = ex.naics.str[:2]
    rows = []
    for ss, n2s in SUPERSECTOR_NAICS2.items():
        sub = ex[ex.naics2.isin(n2s)]
        row = {"industry_code": ss}
        for m, g in sub.groupby("measure"):
            d = g.dropna(subset=["exposure_z", "emp"])
            row[m] = (float((d.exposure_z * d.emp).sum() / d.emp.sum())
                      if d.emp.sum() > 0 else np.nan)
        rows.append(row)
    p = pd.DataFrame(rows).set_index("industry_code")
    return ((p - p.mean()) / p.std(ddof=0)).reset_index()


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
    # wide outcomes per (industry, quarter)
    w = n3.pivot_table(index=["naics3", "date", "yq",
                              "post_chatgpt", "post_o3"],
                       columns="measure", values="value").reset_index()
    w["churn"] = w.gross_job_gains + w.gross_job_losses
    for c in ["gross_job_gains", "gross_job_losses", "churn"]:
        w[f"log_{c}"] = np.log(w[c].where(w[c] > 0))
    ex = _ex_naics3()
    return w.merge(ex, on="naics3", how="left")


def build_supersector_panel() -> pd.DataFrame:
    b = _bed_quarterly()
    ss = b[b.naics_level == "supersector"].copy()
    keep = ["estab_births", "estab_deaths",
            "gross_job_gains", "gross_job_losses"]
    ss = ss[ss.measure.isin(keep)]
    w = ss.pivot_table(index=["industry_code", "date", "yq",
                              "post_chatgpt", "post_o3"],
                       columns="measure", values="value").reset_index()
    for c in keep:
        if c in w.columns:
            w[f"log_{c}"] = np.log(w[c].where(w[c] > 0))
    ex = _ex_supersector()
    return w.merge(ex, on="industry_code", how="left")


# ---------- run ----------

def _drop_pandemic(df):
    return df[~df.date.between(pd.Timestamp("2020-01-01"),
                               pd.Timestamp("2021-12-31"))]


def main():
    print("Phase 6b — BED panel TWFE (parallels Phase 4b on the CD side)\n"
          "log(Y)_it = α_i + γ_t + β·(exposure × post) + ε; "
          "SE clustered by industry; p_wcb = WCB B=999 (FWL).\n")

    n3 = build_naics3_panel()
    ss = build_supersector_panel()
    print(f"NAICS-3 panel: {n3.shape}  industries={n3.naics3.nunique()}  "
          f"quarters={n3.yq.nunique()}")
    print(f"Supersector panel: {ss.shape}  industries={ss.industry_code.nunique()}  "
          f"quarters={ss.yq.nunique()}\n")

    rows = []
    for sample_name, n3_df, ss_df in [
        ("full", n3, ss),
        ("drop_2020-21", _drop_pandemic(n3), _drop_pandemic(ss)),
    ]:
        # NAICS-3: gains, losses, churn
        for outcome in ["log_gross_job_gains", "log_gross_job_losses",
                        "log_churn"]:
            for meas in MEASURES:
                for brk in ("post_chatgpt", "post_o3"):
                    b, se, p_c, p_w, qcrit, n, n_cl = twfe_and_wcb(
                        n3_df, "naics3", outcome, meas, brk)
                    rows.append({"sample": sample_name, "level": "naics3",
                                 "outcome": outcome, "break": brk,
                                 "measure": LABEL[meas],
                                 "beta": round(b, 4), "se": round(se, 4),
                                 "p_cluster": round(p_c, 3),
                                 "p_wcb": round(p_w, 3),
                                 "wcb_crit": round(qcrit, 3),
                                 "ci_lo": round(b - qcrit * se, 4),
                                 "ci_hi": round(b + qcrit * se, 4),
                                 "n_obs": n, "n_clusters": n_cl})
        # Supersector: births, deaths (+ gains/losses for completeness)
        for outcome in ["log_estab_births", "log_estab_deaths",
                        "log_gross_job_gains", "log_gross_job_losses"]:
            for meas in MEASURES:
                for post in ["post_chatgpt", "post_o3"]:
                    b, se, p_c, p_w, qcrit, n, n_cl = twfe_and_wcb(
                        ss_df, "industry_code", outcome, meas, post)
                    rows.append({"sample": sample_name, "level": "supersector",
                                 "outcome": outcome, "break": post,
                                 "measure": LABEL[meas],
                                 "beta": round(b, 4), "se": round(se, 4),
                                 "p_cluster": round(p_c, 3),
                                 "p_wcb": round(p_w, 3),
                                 "wcb_crit": round(qcrit, 3),
                                 "ci_lo": round(b - qcrit * se, 4),
                                 "ci_hi": round(b + qcrit * se, 4),
                                 "n_obs": n, "n_clusters": n_cl})

    tab = pd.DataFrame(rows)
    tab.to_csv(TABS / "phase6b_bed_panel_twfe.csv", index=False)

    # print compact summaries
    for level in ["naics3", "supersector"]:
        for sample in ["full", "drop_2020-21"]:
            sub = tab[(tab.level == level) & (tab["sample"] == sample)]
            if sub.empty:
                continue
            print(f"\n=== {level}  sample={sample} ===")
            print(sub.pivot_table(
                index=["outcome", "break"], columns="measure",
                values=["beta", "p_wcb"]).to_string())

    print("\ntable -> paper/tables/phase6b_bed_panel_twfe.csv")


if __name__ == "__main__":
    main()
