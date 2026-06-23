"""Phase 4b — entry test at NAICS-3 (~86 industries) + inference hardening.

This redoes Phase 4 at NAICS-3 — the full power the public BFS supports for
the entry question — and adds two referee-proofing layers:

  * Wild-cluster bootstrap p-values (Rademacher, B=999) on the headline TWFE
    interaction. We use the Frisch–Waugh–Lovell projection so each bootstrap
    iteration is a 1-regressor regression on residualised data (microseconds
    per iter), not a full 86×96 dummy refit.
  * "Drop 2020Q1–2021Q4" robustness column — the BFS pandemic surge is
    industry-concentrated (Decker–Haltiwanger 2023); month FE absorbs the
    common component but a referee will still ask for the explicit drop.

Outcome: log(BA) (BFS weekly NAICS-3 summed to monthly; HBA/BF not published
at NAICS-3 in public BFS). SE clustered by NAICS-3 throughout.
"""

from __future__ import annotations

import hashlib
import pathlib
import sys

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = pathlib.Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
TABS = ROOT / "paper" / "tables"

MEASURES = ["expo_z_AIIE_published", "expo_z_AIOE", "expo_z_Eloundou_GPT",
            "expo_z_SML", "expo_z_Webb_AI",
            "expo_z_AEI_usage", "expo_z_AEI_automation"]
LABEL = {"expo_z_AIIE_published": "AIIE", "expo_z_AIOE": "AIOE",
         "expo_z_Eloundou_GPT": "Eloundou", "expo_z_SML": "SML",
         "expo_z_Webb_AI": "Webb", "expo_z_AEI_usage": "AEI usage",
         "expo_z_AEI_automation": "AEI automation"}


def load_panel(drop_pandemic: bool = False) -> pd.DataFrame:
    d = pd.read_parquet(PROC / "bfs_naics3_month_with_exposure.parquet")
    d = d.dropna(subset=MEASURES + ["log_ba"]).copy()
    if drop_pandemic:
        d = d[~d.date.between(pd.Timestamp("2020-01-01"),
                              pd.Timestamp("2021-12-31"))]
    return d


def _within_resid(df: pd.DataFrame, y: str) -> np.ndarray:
    """Residualise y against C(naics3) + C(ym) — exact two-way FE projection."""
    m = smf.ols(f"{y} ~ C(naics3) + C(ym)", df).fit()
    return df[y].values - m.fittedvalues.values


def _cluster_se(x: np.ndarray, e: np.ndarray, cl_idx: np.ndarray,
                 n_cl: int) -> float:
    """Liang–Zeger sandwich SE for a 1-regressor OLS (vectorised by bincount)."""
    xx_inv = 1.0 / np.dot(x, x)
    ge = np.bincount(cl_idx, weights=x * e, minlength=n_cl)
    meat = float(np.dot(ge, ge))
    return float(np.sqrt(xx_inv * meat * xx_inv))


def _stable_seed(base: int, *parts: str) -> int:
    """Deterministic seed independent of PYTHONHASHSEED (reproducible WCB)."""
    h = hashlib.md5("|".join(parts).encode("utf-8")).hexdigest()
    return base + int(h[:8], 16)


def twfe_and_wcb(df: pd.DataFrame, measure: str, post: str,
                 B: int = 999, seed: int = 20260519):
    """β, cluster SE, cluster p, WCB p, and the WCB critical value.

    wcb_crit = 0.95 quantile of the bootstrap |t| distribution; the
    WCB-implied 95% interval is β ± wcb_crit·SE, which excludes zero iff
    p_wcb <= 0.05 (test/interval duality)."""
    df = df.copy()
    df["E_post"] = df[measure] * df[post]
    y_t = _within_resid(df, "log_ba")
    x_t = _within_resid(df, "E_post")
    # cluster indices as 0..n-1 ints for np.bincount
    uniq, cl_idx = np.unique(df.naics3.values, return_inverse=True)
    n_cl = len(uniq)
    xx = float(np.dot(x_t, x_t))
    b = float(np.dot(x_t, y_t) / xx)
    e = y_t - b * x_t
    se = _cluster_se(x_t, e, cl_idx, n_cl)
    t_obs = b / se
    from scipy.stats import norm
    p_cluster = 2 * (1 - norm.cdf(abs(t_obs)))

    # WCB: H0 β=0 → restricted residuals = y_t. Draw Rademacher cluster
    # weights, scale residuals, recompute β/SE/t each iteration.
    rng = np.random.default_rng(_stable_seed(seed, measure, post))
    t_boot = np.empty(B)
    for bi in range(B):
        w = rng.choice([-1.0, 1.0], size=n_cl)
        y_b = y_t * w[cl_idx]
        b_b = float(np.dot(x_t, y_b) / xx)
        e_b = y_b - b_b * x_t
        t_boot[bi] = b_b / _cluster_se(x_t, e_b, cl_idx, n_cl)
    p_wcb = float((np.abs(t_boot) >= abs(t_obs)).mean())
    wcb_crit = float(np.quantile(np.abs(t_boot), 0.95))
    return b, se, p_cluster, p_wcb, wcb_crit


def main():
    print("Phase 4b — NAICS-3 entry test + inference hardening\n"
          "TWFE β (exposure z × post) on log(BA); SE clustered by NAICS-3;\n"
          "p_wcb = wild-cluster bootstrap (Rademacher, B=999, FWL).\n")
    rows = []
    panels = {"full": load_panel(False),
              "drop_2020-21": load_panel(True)}
    for sample, d in panels.items():
        for post in ["post_chatgpt", "post_o3"]:
            for meas in MEASURES:
                b, se, p_c, p_w, qcrit = twfe_and_wcb(d, meas, post, B=999)
                rows.append({"sample": sample, "break": post,
                             "measure": LABEL[meas],
                             "beta": round(b, 4), "se": round(se, 4),
                             "p_cluster": round(p_c, 3),
                             "p_wcb": round(p_w, 3),
                             "wcb_crit": round(qcrit, 3),
                             "ci_lo": round(b - qcrit * se, 4),
                             "ci_hi": round(b + qcrit * se, 4),
                             "n_obs": len(d),
                             "n_clusters": d.naics3.nunique()})
    tab = pd.DataFrame(rows)
    tab.to_csv(TABS / "phase4b_twfe_naics3.csv", index=False)
    print(tab.pivot_table(index=["sample", "measure"], columns="break",
                          values=["beta", "p_cluster", "p_wcb"]).to_string())

    # horse-race: cross-sectional R² for clean pre→post Δlog(BA), n≈86 ind.
    d = load_panel(False)
    d["yr"] = d.date.dt.year
    pre = d[d.yr.between(2018, 2019)].groupby("naics3").log_ba.mean()
    pos = d[d.yr.between(2023, 2024)].groupby("naics3").log_ba.mean()
    delta = (pos - pre).rename("d_logba").reset_index()
    expo = d.groupby("naics3")[MEASURES].first().reset_index()
    base = delta.merge(expo, on="naics3").dropna()
    print(f"\nHorse-race — single-predictor R² for Δlog(BA) 2023-24 vs 2018-19 "
          f"(n={len(base)} NAICS-3 industries):")
    hr = []
    for c in MEASURES:
        s = base[[c, "d_logba"]].dropna()
        r2 = float(np.corrcoef(s[c], s.d_logba)[0, 1] ** 2)
        slope = float(np.polyfit(s[c], s.d_logba, 1)[0])
        hr.append({"predictor": LABEL[c], "slope": round(slope, 4),
                   "R2": round(r2, 3), "n": len(s)})
    hr = pd.DataFrame(hr).sort_values("R2", ascending=False)
    print(hr.to_string(index=False))
    hr.to_csv(TABS / "phase4b_horserace_naics3.csv", index=False)
    print("\ntables -> paper/tables/phase4b_*.csv")


if __name__ == "__main__":
    main()
