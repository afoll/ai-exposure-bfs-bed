"""Phase 4.3 — TWFE per measure + horse-race (exploratory).

TWFE: log(Y)_it = α_i + γ_t + β·(exposure_i · post_t) + ε
  industry FE α_i (absorbs time-invariant exposure level) + month FE γ_t
  (absorbs post + all common shocks incl. pandemic). β = differential
  post-break effect per +1 SD exposure. SE clustered by industry.
  **~19 clusters — cluster SEs are anti-conservative; treat p-values as
  indicative. Exploratory first pass, not final inference.**

Horse-race: (a) cross-sectional predictive R² of each measure for the clean
pre→post Δlog(HBA); (b) does AEI *realized* usage out-predict the *ex-ante*
measures? Outcomes: log(HBA) primary, log(BA) secondary; breaks ChatGPT & o3.
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
from phase4_lib import (LABEL, MEASURES, TABS, add_aei_latest, load_panel,
                        prepost_change)


def twfe(d, outcome, measure, post):
    s = d.copy()
    s["E_post"] = s[measure] * s[post]
    m = smf.ols(f"{outcome} ~ E_post + C(naics_sector) + C(ym)", s).fit(
        cov_type="cluster", cov_kwds={"groups": s.naics_sector})
    return m.params["E_post"], m.bse["E_post"], m.pvalues["E_post"]


def main() -> None:
    d = add_aei_latest(load_panel())

    # ---- TWFE table: one spec per measure x outcome x break ----
    rows = []
    for outcome in ["log_hba", "log_ba"]:
        for post in ["post_chatgpt", "post_o3"]:
            for meas in MEASURES:
                b, se, p = twfe(d, outcome, meas, post)
                rows.append({"outcome": outcome, "break": post,
                             "measure": LABEL[meas], "beta": round(b, 4),
                             "se": round(se, 4), "p": round(p, 3)})
    tab = pd.DataFrame(rows)
    tab.to_csv(TABS / "phase4_twfe.csv", index=False)
    print("TWFE β (exposure z × post) — clustered by industry (~19):\n")
    print(tab.pivot_table(index=["outcome", "measure"], columns="break",
                          values=["beta", "p"]).to_string())

    # ---- horse-race: cross-sectional predictive R² for clean pre→post ----
    base = prepost_change(d, "log_hba")
    aei = d.groupby("naics_sector").AEI_usage.first()
    base = base.merge(aei.rename("AEI_usage"), on="naics_sector", how="left")
    print("\nHorse-race — single-predictor R² for Δlog(HBA) 2023–24 vs "
          f"2018–19 (n={base.d_outcome.notna().sum()} sectors):")
    hr = []
    for c in MEASURES + ["AEI_usage"]:
        s = base[[c, "d_outcome"]].dropna()
        r2 = np.corrcoef(s[c], s.d_outcome)[0, 1] ** 2
        sign = "+" if np.polyfit(s[c], s.d_outcome, 1)[0] > 0 else "-"
        hr.append({"predictor": LABEL[c], "R2": round(r2, 3), "sign": sign})
    hr = pd.DataFrame(hr).sort_values("R2", ascending=False)
    print(hr.to_string(index=False))
    hr.to_csv(TABS / "phase4_horserace.csv", index=False)

    # ---- AEI realized vs best ex-ante, jointly ----
    s = base[MEASURES + ["AEI_usage", "d_outcome"]].dropna()
    j = smf.ols("d_outcome ~ expo_z_SML + AEI_usage", s).fit()
    print("\nΔlog(HBA) ~ SML + AEI_usage (do they add separately?):")
    print(f"  SML  β={j.params['expo_z_SML']:+.3f} (p={j.pvalues['expo_z_SML']:.2f})"
          f"   AEI β={j.params['AEI_usage']:+.3f} (p={j.pvalues['AEI_usage']:.2f})"
          f"   R²={j.rsquared:.2f}  n={int(j.nobs)}")
    print("\ntables -> paper/tables/phase4_twfe.csv, phase4_horserace.csv")


if __name__ == "__main__":
    print("Phase 4.3 — TWFE + horse-race (exploratory, ~19 clusters):\n")
    main()
