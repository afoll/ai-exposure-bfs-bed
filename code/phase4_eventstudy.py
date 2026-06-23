"""Phase 4.2 — continuous-treatment event studies (ChatGPT 2022-11, o3 2025-04).

Spec: log(HBA)_it = α_i + γ_t + Σ_{b≠base} β_b · exposure_i · 1[bin_t=b] + ε
  industry FE α_i + month FE γ_t (absorbs all common shocks incl. pandemic);
  exposure_i is the z-scored measure; quarterly event-time bins; base = the
  two quarters immediately before the break (β=0 there by construction;
  args base_lo=-2, base_hi=-1).
SE clustered by industry. **n≈19 clusters → CIs are indicative only**; the
o3 window is short (≤4 post quarters) and explicitly underpowered.
"""

from __future__ import annotations

import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
from phase4_lib import CHATGPT, COLOR, FIGS, LABEL, O3, load_panel


def event_study(d, measure, t0, win, base_lo, base_hi):
    s = d[(d.date >= t0 - pd.DateOffset(months=win))
          & (d.date < t0 + pd.DateOffset(months=win))].copy()
    qoff = ((s.date.dt.year - t0.year) * 12
            + (s.date.dt.month - t0.month)) // 3  # quarter index rel. to t0
    s["qbin"] = qoff
    base = s.qbin.between(base_lo, base_hi)
    s["E"] = s[measure]
    bins = sorted(b for b in s.qbin.unique() if not (base_lo <= b <= base_hi))
    nm = {b: f"x_{'m' if b < 0 else 'p'}{abs(b)}" for b in bins}  # patsy-safe
    for b in bins:
        s[nm[b]] = s.E * (s.qbin == b).astype(int)
    s.loc[base, list(nm.values())] = 0.0
    terms = " + ".join(nm.values())
    m = smf.ols(f"log_hba ~ {terms} + C(naics_sector) + C(ym)", s).fit(
        cov_type="cluster", cov_kwds={"groups": s.naics_sector})
    out = [(b, m.params[nm[b]], m.bse[nm[b]]) for b in bins]
    return pd.DataFrame(out, columns=["qbin", "beta", "se"])


def main() -> None:
    d = load_panel()
    panels = [
        ("ChatGPT (2022-11)", CHATGPT, 30, -2, -1),   # ±30m, base = 2 q pre
        ("o3 (2025-04) — underpowered", O3, 13, -2, -1),
    ]
    measures = ["expo_z_AIOE", "expo_z_Eloundou_GPT", "expo_z_SML"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), sharey=False)
    for ax, (title, t0, win, blo, bhi) in zip(axes, panels):
        for meas in measures:
            es = event_study(d, meas, t0, win, blo, bhi)
            lab = LABEL[meas]
            ax.errorbar(es.qbin, es.beta, yerr=1.96 * es.se, fmt="o-",
                        ms=4, lw=1.2, capsize=2, color=COLOR[lab], label=lab)
        ax.axhline(0, color="0.7", lw=.8)
        ax.axvline(-0.5, color="0.5", ls="--", lw=.9)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("quarters relative to break", fontsize=8)
        ax.set_ylabel("β: exposure(z) × period on log HBA", fontsize=8)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.grid(False)
        ax.legend(frameon=False, fontsize=8)
    fig.suptitle("Continuous-treatment event studies — differential log-HBA "
                 "trajectory by AI exposure", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    out = FIGS / "phase4_event_studies.png"
    fig.savefig(out, dpi=200)

    # compact text summary: post-break average β per measure (ChatGPT)
    print("ChatGPT event study — mean post-break β (quarters ≥ 0):")
    for meas in measures:
        es = event_study(d, meas, CHATGPT, 30, -2, -1)
        post = es[es.qbin >= 0]
        print(f"  {LABEL[meas]:14s} mean β={post.beta.mean():+.4f} "
              f"(range {post.beta.min():+.3f}..{post.beta.max():+.3f})")
    print(f"\nfigure -> {out.relative_to(out.parents[2])}")


if __name__ == "__main__":
    print("Phase 4.2 — event studies (exploratory, ~19 clusters):")
    main()
