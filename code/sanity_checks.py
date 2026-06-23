"""Phase 3 — sanity checks + one publication-style figure (unblocked).

Checks:
 1. BFS national annual BA/HBA totals vs the well-known published magnitudes
    (≈4.4M BA in 2019 rising to the 5.4M-class pandemic surge, per
    Decker–Haltiwanger 2023 / Census BFS).
 2. AIIE face validity: top/bottom industries vs the AIOE paper's ranking
    (high: information/finance/professional; low: agriculture/logging).
 3. 2020–21 BFS surge visible (the anomaly the brief flags).

Figure: US monthly Business Applications vs High-Propensity, 2018–2026, with
AI-regime shading. Publication style — no gridlines, one consistent palette.
"""

from __future__ import annotations

import pathlib

import matplotlib.pyplot as plt
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
FIGS = ROOT / "paper" / "figures"
FIGS.mkdir(parents=True, exist_ok=True)

# one colour per series, reused everywhere (brief convention)
C_BA, C_HBA = "#1b4965", "#c1666b"


def check_bfs_totals() -> None:
    tot = pd.read_parquet(PROC / "bfs_national_total_month.parquet")
    tot = tot[tot.sa == "U"].copy()
    tot["year"] = tot.date.dt.year
    ann = tot.groupby("year")[["BA_BA", "BA_HBA"]].sum()
    ann = ann[(ann.index >= 2018) & (ann.index <= 2025)]
    print("BFS national annual totals (unadjusted), millions:")
    print((ann / 1e6).round(2).to_string())
    surge = ann.loc[2021, "BA_BA"] / ann.loc[2019, "BA_BA"] - 1
    print(f"  2021 vs 2019 BA growth: {surge:+.0%}  "
          f"(expect a large pandemic surge — Decker–Haltiwanger 2023)")


def check_aiie_face_validity() -> None:
    a = pd.read_parquet(PROC / "exposure_aioe_aiie_naics4.parquet")
    a = a.sort_values("aiie")
    print("\nAIIE lowest-exposure industries:")
    print(a.head(5)[["naics4", "industry_title", "aiie"]].to_string(index=False))
    print("AIIE highest-exposure industries:")
    print(a.tail(5)[["naics4", "industry_title", "aiie"]].to_string(index=False))


def figure_bfs_national() -> None:
    tot = pd.read_parquet(PROC / "bfs_national_total_month.parquet")
    tot = tot[tot.sa == "U"].sort_values("date")

    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.plot(tot.date, tot.BA_BA / 1e3, color=C_BA, lw=1.6,
            label="Business Applications (BA)")
    ax.plot(tot.date, tot.BA_HBA / 1e3, color=C_HBA, lw=1.6,
            label="High-Propensity (HBA)")

    for x0, x1, lab in [
        ("2018-01-01", "2022-10-31", "pre-ChatGPT"),
        ("2022-11-01", "2025-03-31", "ChatGPT era"),
        ("2025-04-01", "2026-04-30", "post-o3"),
    ]:
        ax.axvspan(pd.Timestamp(x0), pd.Timestamp(x1),
                   color="0.92" if lab != "ChatGPT era" else "0.85",
                   lw=0, zorder=0)
        ax.text(pd.Timestamp(x0) + (pd.Timestamp(x1) - pd.Timestamp(x0)) / 2,
                ax.get_ylim()[1], lab, ha="center", va="top",
                fontsize=8, color="0.35")

    ax.set_ylabel("Applications per month (thousands)")
    ax.set_xlabel("")
    ax.set_title("US monthly business applications, 2018–2026 "
                 "(unadjusted)", fontsize=11)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(False)
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    fig.tight_layout()
    out = FIGS / "bfs_national_applications_2018_2026.png"
    fig.savefig(out, dpi=200)
    print(f"\n  figure -> {out.relative_to(ROOT)}")


if __name__ == "__main__":
    check_bfs_totals()
    check_aiie_face_validity()
    figure_bfs_national()
    print("\nSanity checks done.")
