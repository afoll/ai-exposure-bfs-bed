"""Sortable, heat-mapped table of the seven AI-exposure z-scores at NAICS-3.

Columns: NAICS-3 | Sector | AIOE | AIIE | Eloundou | SML | Webb | AEI usage | AEI automation
The five ex-ante measures plus the two realized Anthropic Economic Index (AEI)
measures (automation share, usage). Cells in the z-score columns are
conditionally formatted on a diverging red (negative) -> white (0) -> green
(positive) scale, clamped at |z| = 2. All columns are click-to-sort
(toggle asc/desc).

Output: data-viz/exposure_zscore_table_naics3.html
Run:    .venv/Scripts/python.exe data-viz/exposure_zscore_table.py
"""
from __future__ import annotations

import html
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parent.parent
EXPO = ROOT / "data" / "processed" / "exposure_industry_long.parquet"
BED = ROOT / "data" / "processed" / "bed_industry_quarterly.parquet"
AEI_AUTO = ROOT / "data" / "processed" / "exposure_aei_automation_industry.parquet"
AEI_USAGE = ROOT / "data" / "processed" / "exposure_aei_usage_industry.parquet"
AEI_RELEASE = "release_2026_03_24"
OUT = ROOT / "data-viz" / "exposure_zscore_table_naics3.html"
SCRIPT_REL = "data-viz/exposure_zscore_table.py"
STAMP = datetime.now().strftime("%Y-%m-%d %H:%M")

Z_CAP = 2.0
MEASURE_COLS = [
    "AIOE", "AIIE_published", "Eloundou_GPT", "SML", "Webb_AI",
    "AEI_usage", "AEI_auto",
]
HEADER_LABELS = {
    "naics": "NAICS-3",
    "sector": "Sector",
    "AIOE": "AIOE",
    "AIIE_published": "AIIE",
    "Eloundou_GPT": "Eloundou",
    "SML": "SML",
    "Webb_AI": "Webb",
    "AEI_usage": "AEI usage",
    "AEI_auto": "AEI automation",
}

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

    # Realized AEI measures (kept separate from the ex-ante matrix): pull the
    # NAICS-3 z-scores for the canonical release and left-merge as two columns.
    for path, zcol, newcol in (
        (AEI_AUTO, "auto_share_z", "AEI_auto"),
        (AEI_USAGE, "usage_z", "AEI_usage"),
    ):
        aei = pd.read_parquet(path)
        aei = aei[
            (aei["naics_level"] == "naics3") & (aei["release"] == AEI_RELEASE)
        ][["naics", zcol]].copy()
        aei["naics"] = aei["naics"].astype(str)
        aei = aei.rename(columns={zcol: newcol})
        wide = wide.merge(aei, on="naics", how="left")

    wide["industry_name"] = wide["industry_name"].fillna(wide["naics"])
    wide["sector_code"] = wide["naics"].astype(str).map(sector_of)
    wide["sector"] = wide["sector_code"].apply(
        lambda c: f"{c} — {SECTOR_LABELS.get(c, c)}"
    )
    return wide


def cell_color(z: float) -> str:
    """Diverging red (-) -> white (0) -> green (+), clamped at |z| = Z_CAP."""
    if pd.isna(z):
        return "#f6f6f6"
    t = max(-1.0, min(1.0, z / Z_CAP))
    if t >= 0:
        r = int(round(255 + (46 - 255) * t))
        g = int(round(255 + (139 - 255) * t))
        b = int(round(255 + (87 - 255) * t))
    else:
        s = -t
        r = int(round(255 + (178 - 255) * s))
        g = int(round(255 + (34 - 255) * s))
        b = int(round(255 + (34 - 255) * s))
    return f"rgb({r},{g},{b})"


def text_color(bg_z: float) -> str:
    if pd.isna(bg_z):
        return "#666"
    return "#111" if abs(bg_z) < 1.4 else "#fff"


def render_row(row: pd.Series) -> str:
    cells = []
    naics = html.escape(str(row["naics"]))
    industry = html.escape(str(row["industry_name"]))
    cells.append(
        f'<td class="naics" data-sort="{naics}" title="{industry}">'
        f"<span class=\"naics-code\">{naics}</span>"
        f"<span class=\"naics-name\"> {industry}</span></td>"
    )
    sector_txt = html.escape(str(row["sector"]))
    sector_sort = html.escape(str(row["sector_code"]))
    cells.append(f'<td class="sector" data-sort="{sector_sort}">{sector_txt}</td>')
    for m in MEASURE_COLS:
        z = row[m]
        if pd.isna(z):
            bg = "#f6f6f6"
            fg = "#888"
            disp = "—"
            sort = ""
        else:
            bg = cell_color(z)
            fg = text_color(z)
            disp = f"{z:+.2f}"
            sort = f"{z:.6f}"
        cells.append(
            f'<td class="z" data-sort="{sort}" '
            f'style="background:{bg};color:{fg};">{disp}</td>'
        )
    return "<tr>" + "".join(cells) + "</tr>"


def render_legend_strip() -> str:
    stops = np.linspace(-Z_CAP, Z_CAP, 9)
    cells = "".join(
        f'<span class="swatch" style="background:{cell_color(z)};'
        f'color:{text_color(z)};">{z:+.1f}</span>'
        for z in stops
    )
    return (
        '<div class="legend">'
        '<span class="legend-label">Cell color (z-score, clamped at &plusmn;2):</span>'
        f"{cells}"
        "</div>"
    )


def render_html(df: pd.DataFrame) -> str:
    headers = ["naics", "sector", *MEASURE_COLS]
    header_cells = []
    for i, key in enumerate(headers):
        col_type = "string" if key in {"naics", "sector"} else "number"
        header_cells.append(
            f'<th data-col="{i}" data-type="{col_type}">'
            f'{HEADER_LABELS[key]}<span class="arrow"></span></th>'
        )
    thead = "<tr>" + "".join(header_cells) + "</tr>"

    df_sorted = df.sort_values("naics", kind="stable")
    rows = "\n".join(render_row(r) for _, r in df_sorted.iterrows())

    footnotes_html = (
        "<ul>"
        "<li>Data: <code>data/processed/exposure_industry_long.parquet</code> "
        "(built by <code>code/build_industry_exposure.py</code>; OEWS-2025 "
        "employment-share weighting of occupation-level scores).</li>"
        "<li>Each measure was independently z-scored across the "
        f"{len(df)} NAICS-3 industries (ddof = 0). Cells display the z-score "
        "rounded to two decimals; sort uses full precision.</li>"
        "<li>AIIE (Brynjolfsson SML-derived index) is published at NAICS-3 only "
        "in this build; cells with no data show &mdash; in light grey.</li>"
        "<li>AEI automation and AEI usage are <em>realized</em> usage from the "
        "Anthropic Economic Index (<code>release_2026_03_24</code>), built by "
        "<code>code/build_aei_automation.py</code> / "
        "<code>code/build_aei_industry_usage.py</code> and z-scored within the "
        "85 NAICS-3 codes &mdash; conceptually distinct from the five ex-ante "
        "exposure measures.</li>"
        "<li>Color scale is diverging: red for negative, white at 0, green for "
        f"positive; clamped at |z| = {Z_CAP}. Text flips to white when |z| "
        "&ge; 1.4 for legibility on saturated cells.</li>"
        "<li>Sort: click any column header to sort ascending; click again to "
        "reverse. NAICS-3 and Sector sort lexicographically by code; the seven "
        "z-score columns sort numerically.</li>"
        "<li>Aggregated sector codes follow BLS convention: Manufacturing "
        "(31-33), Retail trade (44-45), Transportation &amp; warehousing "
        "(48-49).</li>"
        "</ul>"
    )

    return f"""<!doctype html>
<html><head>
<meta charset="utf-8">
<title>AI-exposure z-score table (NAICS-3, n={len(df)})</title>
<style>
  body {{ font-family: Helvetica, Arial, sans-serif; background:#fff;
         margin:0; padding:24px; color:#222; }}
  .wrap {{ max-width: 1200px; margin: 0 auto; }}
  h1 {{ font-size: 18px; margin: 0 0 4px 0; }}
  .subtitle {{ font-size: 12.5px; color:#555; margin-bottom: 14px; }}
  .legend {{ margin: 8px 0 14px 0; font-size: 12px; color:#333; }}
  .legend-label {{ margin-right: 8px; vertical-align: middle; }}
  .swatch {{ display:inline-block; width:42px; padding:3px 0;
             text-align:center; font-size:11px; border:1px solid #ccc;
             border-right:none; }}
  .swatch:last-child {{ border-right:1px solid #ccc; }}
  table {{ border-collapse: collapse; width: 100%; font-size: 12.5px; }}
  th, td {{ padding: 6px 10px; border: 1px solid #d8d8d8;
            text-align: left; white-space: nowrap; }}
  th {{ background:#1b4965; color:#fff; cursor:pointer;
        user-select:none; position: sticky; top:0; z-index:1; }}
  th .arrow {{ display:inline-block; width:10px; margin-left:6px;
               color:#cfd9e3; }}
  th.sorted-asc .arrow::after  {{ content: "\\25B2"; color:#fff; }}
  th.sorted-desc .arrow::after {{ content: "\\25BC"; color:#fff; }}
  td.naics .naics-code {{ font-weight:600; font-family:Menlo,Consolas,monospace; }}
  td.naics .naics-name {{ color:#444; }}
  td.z {{ text-align:right; font-variant-numeric: tabular-nums;
          font-family: Menlo, Consolas, monospace; }}
  tbody tr:hover td {{ outline: 1px solid rgba(0,0,0,0.25);
                       outline-offset: -1px; }}
  footer {{ margin-top: 18px; font-size: 12px; color:#333;
            max-width: 1100px; line-height: 1.5; }}
  footer ul {{ padding-left: 18px; }}
  .stamp {{ color:#888; font-size: 10.5px; margin-top: 10px; }}
  code {{ background:#f1f1f1; padding:1px 4px; border-radius:3px; }}
</style>
</head>
<body>
<div class="wrap">
  <h1>AI-exposure z-scores at NAICS-3 ({len(df)} industries)</h1>
  <div class="subtitle">
    Seven measures (five ex-ante, two realized AEI), each z-scored across
    NAICS-3 industries.
    Color: red (negative) &rarr; white (0) &rarr; green (positive).
    Click any column header to sort.
  </div>
  {render_legend_strip()}
  <table id="ztab">
    <thead>{thead}</thead>
    <tbody>{rows}</tbody>
  </table>
  <footer>
    {footnotes_html}
    <div class="stamp">Generated {STAMP} by <code>{SCRIPT_REL}</code></div>
  </footer>
</div>
<script>
(function() {{
  const table = document.getElementById("ztab");
  const tbody = table.tBodies[0];
  const headers = table.tHead.rows[0].cells;
  let lastCol = -1, dir = 1;

  for (const th of headers) {{
    th.addEventListener("click", () => {{
      const col = +th.dataset.col;
      const type = th.dataset.type;
      dir = (col === lastCol) ? -dir : 1;
      lastCol = col;

      for (const h of headers) {{
        h.classList.remove("sorted-asc", "sorted-desc");
      }}
      th.classList.add(dir === 1 ? "sorted-asc" : "sorted-desc");

      const rows = Array.from(tbody.rows);
      rows.sort((a, b) => {{
        const av = a.cells[col].dataset.sort;
        const bv = b.cells[col].dataset.sort;
        if (type === "number") {{
          const an = av === "" ? Number.POSITIVE_INFINITY : parseFloat(av);
          const bn = bv === "" ? Number.POSITIVE_INFINITY : parseFloat(bv);
          return (an - bn) * dir;
        }}
        return av.localeCompare(bv) * dir;
      }});
      for (const r of rows) tbody.appendChild(r);
    }});
  }}
}})();
</script>
</body></html>
"""


def main() -> None:
    OUT.parent.mkdir(exist_ok=True)
    df = load_wide()
    OUT.write_text(render_html(df), encoding="utf-8")
    print(f"wrote {OUT.relative_to(ROOT)}  n={len(df)}")


if __name__ == "__main__":
    main()
