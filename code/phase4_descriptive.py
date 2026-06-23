"""Phase 4.1 — descriptive scatters: pre→post Δlog(HBA) vs each exposure.

One panel per measure (4 ex-ante + AEI realized usage). Clean windows
(2018–19 vs 2023–24) bracket out the 2020–21 pandemic surge. OLS slope + R²
annotated. Exploratory: n≈19 sectors — read as suggestive, not inferential.
"""

from __future__ import annotations

import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
from phase4_lib import (COLOR, FIGS, LABEL, MEASURES, add_aei_latest,
                        load_panel, prepost_change)


def main() -> None:
    d = add_aei_latest(load_panel())
    base = prepost_change(d, "log_hba")
    aei = (d.groupby("naics_sector").AEI_usage.first()
           .rename("AEI_usage").reset_index())
    df = base.merge(aei, on="naics_sector", how="left")

    cols = MEASURES + ["AEI_usage"]
    fig, axes = plt.subplots(2, 3, figsize=(12, 7.2))
    rows = []
    for ax, c in zip(axes.flat, cols):
        lab = LABEL[c]
        s = df[[c, "d_outcome"]].dropna()
        x, y = s[c].values, s.d_outcome.values
        b1, b0 = np.polyfit(x, y, 1)
        r = np.corrcoef(x, y)[0, 1]
        ax.scatter(x, y, s=28, color=COLOR[lab], alpha=.85,
                   edgecolor="white", linewidth=.5)
        xs = np.linspace(x.min(), x.max(), 50)
        ax.plot(xs, b0 + b1 * xs, color=COLOR[lab], lw=1.4)
        ax.axhline(0, color="0.8", lw=.8, zorder=0)
        ax.set_title(f"{lab}   (slope={b1:+.3f}, R²={r**2:.2f}, n={len(s)})",
                     fontsize=9)
        ax.set_xlabel(f"{lab} exposure (z)", fontsize=8)
        ax.set_ylabel("Δ log HBA  2023–24 vs 2018–19", fontsize=8)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.grid(False)
        rows.append({"measure": lab, "slope": round(b1, 4),
                     "r2": round(r ** 2, 3), "n": len(s)})
    axes.flat[-1].axis("off")  # 6th cell unused (5 measures)
    fig.suptitle("Pre→post change in high-propensity business applications "
                 "vs ex-ante AI exposure (NAICS sectors)", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    out = FIGS / "phase4_descriptive_scatters.png"
    fig.savefig(out, dpi=200)
    summary = pd.DataFrame(rows)
    print(summary.to_string(index=False))
    print(f"\nfigure -> {out.relative_to(out.parents[2])}")


if __name__ == "__main__":
    print("Phase 4.1 — descriptive scatters (Δlog HBA vs exposure):")
    main()
