"""Paper figure for Section 5.1: three dimensions of AI exposure at NAICS-3.

x = capability-family mean z-score (AIOE, Eloundou-GPT, AIIE)
y = SML z-score
bubble area = Webb z-score, shifted to min ~= 0 (size must be non-negative)
color = 2-digit NAICS sector (tab20 palette)

Output: paper/figures/draft3_exposure_three_dims_naics3.png
Print version of the data-viz prototype data-viz/exposure_bubble_scatter_v2.

Run: .venv/Scripts/python.exe code/paper_figure_exposure_three_dims.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parents[1]
EXPO = ROOT / "data" / "processed" / "exposure_industry_long.parquet"
BED = ROOT / "data" / "processed" / "bed_industry_quarterly.parquet"
OUT = ROOT / "paper" / "figures" / "draft3_exposure_three_dims_naics3.png"

CAPABILITY = ["AIOE", "Eloundou_GPT", "AIIE_published"]

SECTOR_LABELS = {
    "11": "Agriculture",
    "21": "Mining",
    "22": "Utilities",
    "23": "Construction",
    "31-33": "Manufacturing",
    "42": "Wholesale",
    "44-45": "Retail",
    "48-49": "Transportation",
    "51": "Information",
    "52": "Finance & insurance",
    "53": "Real estate",
    "54": "Professional services",
    "55": "Mgmt of companies",
    "56": "Admin & waste",
    "61": "Education",
    "62": "Health care",
    "71": "Arts & rec",
    "72": "Accommodation & food",
    "81": "Other services",
    "99": "Unclassified",
}

LABEL_OUTLIERS = {"518", "541", "551", "523", "622", "111", "311", "722", "236"}


def sector_of(naics3: str) -> str:
    d2 = naics3[:2]
    if d2 in {"31", "32", "33"}:
        return "31-33"
    if d2 in {"44", "45"}:
        return "44-45"
    if d2 in {"48", "49"}:
        return "48-49"
    return d2


def load_wide() -> pd.DataFrame:
    df = pd.read_parquet(EXPO)
    df = df[df["naics_level"] == "naics3"].copy()
    wide = df.pivot_table(
        index="naics", columns="measure", values="exposure_z", aggfunc="first"
    ).reset_index()
    wide.columns.name = None
    wide["capability_z"] = wide[CAPABILITY].mean(axis=1, skipna=True)
    wide["sector2"] = wide["naics"].astype(str).map(sector_of)

    bed = pd.read_parquet(BED)
    cw = (
        bed[["naics3", "industry_name"]]
        .dropna()
        .drop_duplicates(subset="naics3")
    )
    cw["naics3"] = cw["naics3"].astype(str)
    wide = wide.merge(cw, left_on="naics", right_on="naics3", how="left").drop(
        columns=["naics3"]
    )
    wide["industry_name"] = wide["industry_name"].fillna(wide["naics"])
    return wide


def main() -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    wide = load_wide()

    sectors_sorted = sorted(wide["sector2"].unique())
    cmap = plt.get_cmap("tab20")
    sector_colors = {
        s: cmap(i / max(len(sectors_sorted) - 1, 1))
        for i, s in enumerate(sectors_sorted)
    }

    webb_shifted = wide["Webb_AI"] - wide["Webb_AI"].min() + 0.1
    sizes = 18 + (webb_shifted / webb_shifted.max()) * 320

    fig, ax = plt.subplots(figsize=(7.0, 6.2))

    for s in sectors_sorted:
        m = wide["sector2"].to_numpy() == s
        ax.scatter(
            wide.loc[m, "capability_z"],
            wide.loc[m, "SML"],
            s=sizes[m],
            c=[sector_colors[s]],
            alpha=0.78,
            edgecolor="white",
            linewidth=0.6,
            label=f"{s} {SECTOR_LABELS.get(s, s)}",
        )

    ax.axhline(0, color="#bbbbbb", lw=0.7, zorder=0)
    ax.axvline(0, color="#bbbbbb", lw=0.7, zorder=0)

    for _, r in wide.iterrows():
        if str(r["naics"]) in LABEL_OUTLIERS:
            ax.annotate(
                str(r["naics"]),
                xy=(r["capability_z"], r["SML"]),
                xytext=(4, 4),
                textcoords="offset points",
                fontsize=7.5,
                color="#222",
            )

    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    ax.grid(False)
    ax.set_xlabel(
        "Capability-family mean exposure (z-score: avg. AIOE, Eloundou, AIIE)",
        fontsize=10,
    )
    ax.set_ylabel("SML exposure (z-score)", fontsize=10)
    ax.tick_params(labelsize=9)

    size_legend_vals = [-2.0, 0.0, 2.0]
    size_handles = []
    for z in size_legend_vals:
        s_shifted = z - wide["Webb_AI"].min() + 0.1
        s_pts = 18 + (s_shifted / webb_shifted.max()) * 320
        size_handles.append(
            plt.scatter(
                [], [], s=s_pts, c="#888888", alpha=0.5, edgecolor="white",
                linewidth=0.6, label=f"Webb z = {z:+.1f}",
            )
        )
    size_leg = ax.legend(
        handles=size_handles,
        loc="upper left",
        bbox_to_anchor=(1.02, 1.0),
        fontsize=8,
        title="Bubble area = Webb z\n(shifted to min $\\approx$ 0)",
        title_fontsize=8.5,
        frameon=False,
        labelspacing=1.2,
        borderpad=0.6,
    )
    ax.add_artist(size_leg)

    sector_handles = [
        plt.Line2D(
            [0], [0],
            marker="o", linestyle="",
            markerfacecolor=sector_colors[s],
            markeredgecolor="white",
            markersize=7,
            label=f"{s} {SECTOR_LABELS.get(s, s)}",
        )
        for s in sectors_sorted
    ]
    ax.legend(
        handles=sector_handles,
        loc="upper left",
        bbox_to_anchor=(1.02, 0.78),
        fontsize=7.5,
        title="NAICS sector (color)",
        title_fontsize=8.5,
        frameon=False,
        labelspacing=0.35,
        handletextpad=0.4,
        borderpad=0.3,
    )

    fig.tight_layout()
    fig.subplots_adjust(right=0.66)
    fig.savefig(OUT, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"wrote {OUT.relative_to(ROOT)}  n={len(wide)}")


if __name__ == "__main__":
    main()
