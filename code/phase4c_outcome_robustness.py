"""Phase 4c — outcome-robustness: BA vs HBA vs projected formations.

Prompted by Goldschlag (2026, agglomerations) — public observation that in
2025 the *filter-based* "likely-employer" series (HBA) and the *model-based*
projected-formation series (PBF4Q) have diverged — and Tedeschi (2026, Stripe
Economics) reframing the divergence as a solo-founder surge. Our headline
entry test runs on HBA; this checks whether the null also holds on BA and
PBF4Q at sector level. (NAICS-3 only carries BA — see phase4b_naics3.)

Spec mirrors Phase 4b at sector level (n=19): TWFE
`log(Y) ~ exposure_i·post_t + C(naics_sector) + C(ym)`, SE clustered by
sector, wild-cluster bootstrap (Rademacher, B=999, via FWL projection).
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

MEASURES = ["expo_z_AIOE", "expo_z_Eloundou_GPT", "expo_z_AIIE_published",
            "expo_z_SML", "expo_z_Webb_AI"]
LABEL = {"expo_z_AIOE": "AIOE", "expo_z_Eloundou_GPT": "Eloundou",
         "expo_z_AIIE_published": "AIIE",
         "expo_z_SML": "SML", "expo_z_Webb_AI": "Webb"}
OUTCOMES = {"log_BA": "BA_BA", "log_HBA": "BA_HBA", "log_PBF4Q": "BF_PBF4Q"}


def load_panel() -> pd.DataFrame:
    d = pd.read_parquet(PROC / "bfs_national_with_exposure.parquet")
    d = d[(d.sa == "U") & (d.naics_sector != "NONAICS")].copy()
    for y, col in OUTCOMES.items():
        v = pd.to_numeric(d[col], errors="coerce")
        d[y] = np.log(v.where(v > 0))
    d["ym"] = d.date.dt.to_period("M").astype(str)
    d["post_chatgpt"] = (d.date >= pd.Timestamp("2022-11-01")).astype(int)
    d["post_o3"] = (d.date >= pd.Timestamp("2025-04-01")).astype(int)
    return d.dropna(subset=MEASURES)


def _within_resid(df, y):
    m = smf.ols(f"{y} ~ C(naics_sector) + C(ym)", df).fit()
    return df[y].values - m.fittedvalues.values


def _cluster_se(x, e, cl_idx, n_cl):
    xx_inv = 1.0 / np.dot(x, x)
    ge = np.bincount(cl_idx, weights=x * e, minlength=n_cl)
    return float(np.sqrt(xx_inv * float(np.dot(ge, ge)) * xx_inv))


def _stable_seed(base: int, *parts: str) -> int:
    """Deterministic seed independent of PYTHONHASHSEED (reproducible WCB)."""
    h = hashlib.md5("|".join(parts).encode("utf-8")).hexdigest()
    return base + int(h[:8], 16)


def twfe_and_wcb(df, outcome, measure, post, B=999, seed=20260519):
    s = df.dropna(subset=[outcome]).copy()
    s["E_post"] = s[measure] * s[post]
    y_t = _within_resid(s, outcome)
    x_t = _within_resid(s, "E_post")
    uniq, cl_idx = np.unique(s.naics_sector.values, return_inverse=True)
    n_cl = len(uniq)
    xx = float(np.dot(x_t, x_t))
    b = float(np.dot(x_t, y_t) / xx)
    e = y_t - b * x_t
    se = _cluster_se(x_t, e, cl_idx, n_cl)
    t_obs = b / se
    p_c = 2 * (1 - norm.cdf(abs(t_obs)))
    rng = np.random.default_rng(_stable_seed(seed, outcome, measure, post))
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
    return b, se, p_c, p_w, wcb_crit, len(s)


def main():
    d = load_panel()
    rows = []
    for outcome in OUTCOMES:
        for post in ["post_chatgpt", "post_o3"]:
            for meas in MEASURES:
                b, se, p_c, p_w, qcrit, n = twfe_and_wcb(d, outcome, meas, post)
                rows.append({"outcome": outcome, "break": post,
                             "measure": LABEL[meas],
                             "beta": round(b, 4), "se": round(se, 4),
                             "p_cluster": round(p_c, 3),
                             "p_wcb": round(p_w, 3),
                             "wcb_crit": round(qcrit, 3),
                             "ci_lo": round(b - qcrit * se, 4),
                             "ci_hi": round(b + qcrit * se, 4),
                             "n_obs": n})
    tab = pd.DataFrame(rows)
    tab.to_csv(TABS / "phase4c_outcome_robustness.csv", index=False)

    print("Phase 4c — sector-level TWFE across outcomes (BA / HBA / PBF4Q)\n"
          "β (exposure z × post) on log(Y); SE clustered by NAICS sector (n=19); "
          "p_wcb = wild-cluster bootstrap (B=999, FWL).\n")
    p = tab.pivot_table(index=["break", "measure"], columns="outcome",
                        values=["beta", "p_wcb"])
    print(p.to_string())

    # quick descriptive: divergence in sector trajectories 2018-19 -> 2023-24
    print("\nMean Δlog by outcome, 2023-24 vs 2018-19, by sector "
          "(positive = growth):")
    d["yr"] = d.date.dt.year
    pre = d[d.yr.between(2018, 2019)].groupby("naics_sector")
    pos = d[d.yr.between(2023, 2024)].groupby("naics_sector")
    delta = pd.concat({y: (pos[y].mean() - pre[y].mean()).rename(y)
                       for y in OUTCOMES}, axis=1)
    summ = delta.describe().loc[["mean", "std", "min", "max"]].round(3)
    print(summ.to_string())
    print(f"\ncorr(ΔlogBA, ΔlogHBA) = "
          f"{delta.log_BA.corr(delta.log_HBA):.3f}; "
          f"corr(ΔlogBA, ΔlogPBF4Q) = "
          f"{delta.log_BA.corr(delta.log_PBF4Q):.3f}; "
          f"corr(ΔlogHBA, ΔlogPBF4Q) = "
          f"{delta.log_HBA.corr(delta.log_PBF4Q):.3f}")


if __name__ == "__main__":
    main()
