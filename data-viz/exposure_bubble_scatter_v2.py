"""Round-1 bubble scatter, redone with sector color-coding and full labels.

x = capability-family mean z-score (AIOE, Eloundou-GPT, AIIE-published)
y = SML z-score
bubble size = Webb z-score, shifted to min=0 (size must be non-negative)
color = 2-digit NAICS sector (Dark24 palette, matches round-2 prototypes)

NAICS-3 only (n=85). Emits a single standalone HTML:
  exposure_bubble_scatter_v2_naics3.html

Run: .venv/Scripts/python.exe data-viz/exposure_bubble_scatter_v2.py

Round-1 single-color version (data-viz/exposure_3d_scatter_*.html) is
preserved for before/after comparison.
"""
from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.colors as pcolors

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parent.parent
EXPO = ROOT / "data" / "processed" / "exposure_industry_long.parquet"
BED = ROOT / "data" / "processed" / "bed_industry_quarterly.parquet"
OUT = ROOT / "data-viz"
SCRIPT_REL = "data-viz/exposure_bubble_scatter_v2.py"
STAMP = datetime.now().strftime("%Y-%m-%d %H:%M")

CAPABILITY = ["AIOE", "Eloundou_GPT", "AIIE_published"]

SECTOR_LABELS = {
    "11": "Agriculture, forestry, fishing",
    "21": "Mining, oil & gas",
    "22": "Utilities",
    "23": "Construction",
    "31-33": "Manufacturing",
    "42": "Wholesale trade",
    "44-45": "Retail trade",
    "48-49": "Transportation & warehousing",
    "51": "Information",
    "52": "Finance & insurance",
    "53": "Real estate",
    "54": "Professional & technical services",
    "55": "Management of companies",
    "56": "Administrative & waste services",
    "61": "Educational services",
    "62": "Health care & social assistance",
    "71": "Arts, entertainment, recreation",
    "72": "Accommodation & food services",
    "81": "Other services",
    "99": "Unclassified",
}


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
    wide["sector_label"] = wide["sector2"].map(SECTOR_LABELS).fillna(wide["sector2"])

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


def sector_color_map(sectors: list[str]) -> dict[str, str]:
    palette = pcolors.qualitative.Dark24
    return {s: palette[i % len(palette)] for i, s in enumerate(sectors)}


def footer_html(footnotes: list[str]) -> str:
    body = "".join(f"<li>{f}</li>" for f in footnotes)
    return (
        '<div style="font-family:Helvetica,Arial,sans-serif;font-size:12px;'
        'color:#333;max-width:1100px;margin:20px auto 30px auto;padding:0 24px;">'
        f"<ul style=\"padding-left:18px;line-height:1.45;\">{body}</ul>"
        f'<p style="color:#888;font-size:10.5px;margin-top:14px;">'
        f"Generated {STAMP} by <code>{SCRIPT_REL}</code></p>"
        "</div>"
    )


def build_figure(wide: pd.DataFrame) -> go.Figure:
    sectors_sorted = sorted(wide["sector2"].unique())
    cmap = sector_color_map(sectors_sorted)

    webb_shifted_all = wide["Webb_AI"] - wide["Webb_AI"].min() + 0.1
    sizeref = 2.0 * webb_shifted_all.max() / (40.0 ** 2)

    fig = go.Figure()
    for s in sectors_sorted:
        sub = wide[wide["sector2"] == s]
        webb_shifted = sub["Webb_AI"] - wide["Webb_AI"].min() + 0.1
        custom = list(
            zip(
                sub["naics"].astype(str),
                sub["industry_name"].astype(str),
                sub["Webb_AI"].round(2),
                sub["SML"].round(2),
                sub["capability_z"].round(2),
                [SECTOR_LABELS.get(s, s)] * len(sub),
            )
        )
        fig.add_trace(
            go.Scatter(
                name=f"{s} {SECTOR_LABELS.get(s, s)}",
                x=sub["capability_z"],
                y=sub["SML"],
                mode="markers",
                marker=dict(
                    size=webb_shifted,
                    sizemode="area",
                    sizeref=sizeref,
                    sizemin=4,
                    color=cmap[s],
                    opacity=0.75,
                    line=dict(width=0.8, color="white"),
                ),
                customdata=custom,
                hovertemplate=(
                    "<b>%{customdata[1]}</b> (NAICS %{customdata[0]})<br>"
                    "Sector: %{customdata[5]}<br>"
                    "Capability mean z: %{customdata[4]}<br>"
                    "SML z: %{customdata[3]}<br>"
                    "Webb z (raw, signed): %{customdata[2]}"
                    "<extra></extra>"
                ),
            )
        )

    fig.update_layout(
        title=dict(
            text=(
                "AI-exposure measures at NAICS-3: bubble scatter of three "
                "dimensions across 85 industries"
                "<br><span style='font-size:12px;color:#555;'>"
                "x = capability-family mean (AIOE / Eloundou / AIIE) z-score "
                "&nbsp;|&nbsp; y = SML z-score &nbsp;|&nbsp; bubble area = "
                "Webb z-score, shifted to min ≈ 0 &nbsp;|&nbsp; color = "
                "2-digit NAICS sector</span>"
            )
        ),
        xaxis=dict(
            title=(
                "Capability-family mean exposure (z-score: average of AIOE, "
                "Eloundou-GPT, AIIE)"
            ),
            zeroline=True,
            zerolinecolor="#bbbbbb",
            zerolinewidth=1,
            showgrid=False,
            showline=True,
            linecolor="#444444",
        ),
        yaxis=dict(
            title="SML exposure (Brynjolfsson et al. 2018) z-score",
            zeroline=True,
            zerolinecolor="#bbbbbb",
            zerolinewidth=1,
            showgrid=False,
            showline=True,
            linecolor="#444444",
        ),
        plot_bgcolor="white",
        paper_bgcolor="white",
        width=1100,
        height=720,
        margin=dict(l=80, r=40, t=120, b=70),
        font=dict(family="Helvetica, Arial, sans-serif", size=12),
        legend=dict(
            title=dict(text="2-digit NAICS sector"),
            font=dict(size=10),
            itemsizing="constant",
            bgcolor="rgba(255,255,255,0.85)",
        ),
    )
    return fig


def main() -> None:
    OUT.mkdir(exist_ok=True)
    wide = load_wide()
    fig = build_figure(wide)
    footnotes = [
        "Data source: <code>data/processed/exposure_industry_long.parquet</code>, "
        "built by <code>code/build_industry_exposure.py</code> from OEWS-2025 "
        "employment-share weighting of occupation-level scores.",
        "Standardization: each underlying measure (AIOE, Eloundou-GPT, AIIE, "
        "SML, Webb) was independently z-scored across the 85 NAICS-3 industries "
        "(ddof = 0). The x-axis is the row-wise average of the three capability "
        "z-scores; SML and Webb are plotted as their own z-scores.",
        "Sample: 85 NAICS-3 industries with non-missing OEWS-2025 employment. "
        "AIIE is only available at NAICS-3 in this build, which is one reason "
        "this prototype is NAICS-3 only.",
        "Bubble sizing: Webb z-scores are signed and can be negative, so they "
        "are shifted to min ≈ 0 (Webb − min(Webb) + 0.1) before being passed to "
        "Plotly's <code>sizemode='area'</code> scaler. Hover tooltips show the "
        "raw, signed Webb z-score so the sign is preserved.",
        "Color: 2-digit NAICS sector. Manufacturing (31-33), retail (44-45), "
        "and transportation/warehousing (48-49) are collapsed per BLS "
        "convention. Palette: Plotly Dark24 (matches the round-2 prototypes).",
        "Cross-measure correlations at NAICS-3 (see "
        "<code>paper/figures/exposure_correlation_naics3.png</code>): AIOE / "
        "Eloundou / AIIE r = 0.91–0.97 (capability triplet); capability vs "
        "SML r ≈ 0.5; capability vs Webb r ≈ 0.12; SML vs Webb r = −0.30. "
        "Encoding Webb in bubble size lets the eye scan for big bubbles that "
        "sit at unexpected (x, y) positions.",
        "Legend toggling: click a sector in the legend to hide it; double-click "
        "to isolate. Useful for spot-checking whether high-Webb industries "
        "concentrate in a particular sector (they do not).",
    ]

    out = OUT / "exposure_bubble_scatter_v2_naics3.html"
    body = fig.to_html(include_plotlyjs="cdn", full_html=False)
    full = (
        "<!doctype html><html><head><meta charset='utf-8'>"
        "<title>AI-exposure bubble scatter v2 (NAICS-3)</title></head>"
        '<body style="background:white;margin:0;padding:0;">'
        f"{body}{footer_html(footnotes)}"
        "</body></html>"
    )
    out.write_text(full, encoding="utf-8")
    print(f"wrote {out.relative_to(ROOT)}  n={len(wide)}")


if __name__ == "__main__":
    main()
