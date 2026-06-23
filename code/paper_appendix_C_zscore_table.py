"""Generate paper/appendix_C_exposure_zscores.tex (Appendix C): NAICS-3 z-score table.

10 columns: NAICS-3 | Industry | Sector | AIOE | AIIE | Eloundou | SML | Webb |
AEI usage | AEI automation. The five ex-ante measures come from
exposure_industry_long.parquet; the two realized-use AEI columns from
exposure_aei_usage_industry.parquet / exposure_aei_automation_industry.parquet
(release 2026-03-24), grouped under an "Ex-ante" / "Realized (AEI)" super-header.
- Rows sorted by AIOE z-score descending.
- z-score cells colored diverging red (-) -> white (0) -> green (+), clamp |z|=2.
- longtable so headers repeat on every page; portrait fits within 1in margins.

Run: .venv/Scripts/python.exe code/paper_appendix_C_zscore_table.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parents[1]
EXPO = ROOT / "data" / "processed" / "exposure_industry_long.parquet"
BED = ROOT / "data" / "processed" / "bed_industry_quarterly.parquet"
AEI_USAGE = ROOT / "data" / "processed" / "exposure_aei_usage_industry.parquet"
AEI_AUTO = ROOT / "data" / "processed" / "exposure_aei_automation_industry.parquet"
AEI_RELEASE = "release_2026_03_24"
NAICS_TITLES = ROOT / "data" / "raw" / "crosswalks" / "naics_2022_2to6_codes.xlsx"
OUT = ROOT / "paper" / "appendix_C_exposure_zscores.tex"

# Manual fallback for NAICS-3 codes that are not 2022 subsector codes:
# retired 2017 codes (carried by AIIE-published, which is on 2017 NAICS)
# and internal placeholders.
EXTRA_TITLES = {
    "442": "Furniture and Home Furnishings Stores",
    "443": "Electronics and Appliance Stores",
    "446": "Health and Personal Care Stores",
    "447": "Gasoline Stations",
    "448": "Clothing and Clothing Accessories Stores",
    "451": "Sporting Goods, Hobby, Musical Instrument, and Book Stores",
    "452": "General Merchandise Stores",
    "453": "Miscellaneous Store Retailers",
    "454": "Nonstore Retailers",
    "511": "Publishing Industries (except Internet)",
    "515": "Broadcasting (except Internet)",
    "999": "Unclassified",
}

Z_CAP = 2.0
# Five ex-ante measures, then the two realized-use AEI metrics (usage first,
# per project convention: usage precedes automation in all tables/figures).
MEASURE_COLS = ["AIOE", "AIIE_published", "Eloundou_GPT", "SML", "Webb_AI",
                "AEI_usage", "AEI_auto"]
N_EXANTE = 5  # first N_EXANTE of MEASURE_COLS are ex-ante; the rest are AEI
MEASURE_HEADERS = {
    "AIOE": "AIOE",
    "AIIE_published": "AIIE",
    "Eloundou_GPT": "Eloundou",
    "SML": "SML",
    "Webb_AI": "Webb",
    "AEI_usage": r"\shortstack{AEI\\usage}",
    "AEI_auto": r"\shortstack{AEI\\autom.}",
}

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
    "52": "Finance",
    "53": "Real estate",
    "54": "Prof. services",
    "55": "Mgmt of cos.",
    "56": "Admin & waste",
    "61": "Education",
    "62": "Health care",
    "71": "Arts & rec",
    "72": "Accom. & food",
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


def latex_escape(s: str) -> str:
    repl = {
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\^{}",
        "\\": r"\textbackslash{}",
    }
    out = []
    for ch in s:
        out.append(repl.get(ch, ch))
    return "".join(out)


def cell_hex(z: float) -> str:
    if pd.isna(z):
        return "F6F6F6"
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
    return f"{r:02X}{g:02X}{b:02X}"


def cell_text_color(z: float) -> str:
    if pd.isna(z) or abs(z) < 1.4:
        return "black"
    return "white"


def fmt_cell(z: float) -> str:
    hexcol = cell_hex(z)
    fg = cell_text_color(z)
    if pd.isna(z):
        body = r"\textcolor{gray}{---}"
    else:
        sign = "+" if z >= 0 else "-"
        body = f"${sign}{abs(z):.2f}$"
        if fg == "white":
            body = rf"\textcolor{{white}}{{{body}}}"
    return rf"\cellcolor[HTML]{{{hexcol}}}{body}"


def shorten(name: str, n: int = 30) -> str:
    if len(name) <= n:
        return name
    return name[: n - 1].rstrip() + "…"


def load_naics3_titles() -> dict[str, str]:
    """Census 2022 NAICS US 3-digit subsector titles.

    Source: Census 2022 NAICS U.S. 2-6 digit codes file
    (https://www.census.gov/naics/2022NAICS/2-6%20digit_2022_Codes.xlsx),
    retrieved 2026-05-30, saved at NAICS_TITLES.
    """
    df = pd.read_excel(NAICS_TITLES)
    code_col = next(c for c in df.columns if "Code" in c)
    title_col = next(c for c in df.columns if "Title" in c)
    df = df[[code_col, title_col]].dropna()
    df[code_col] = df[code_col].astype(str).str.strip()
    df[title_col] = df[title_col].astype(str).str.strip()
    df = df[df[code_col].str.len() == 3]
    titles = dict(zip(df[code_col], df[title_col]))
    titles.update(EXTRA_TITLES)
    return titles


def load_wide() -> pd.DataFrame:
    df = pd.read_parquet(EXPO)
    df = df[df["naics_level"] == "naics3"].copy()
    wide = df.pivot_table(
        index="naics", columns="measure", values="exposure_z", aggfunc="first"
    ).reset_index()
    wide.columns.name = None

    titles = load_naics3_titles()
    wide["naics"] = wide["naics"].astype(str)
    wide["industry_name"] = wide["naics"].map(titles)

    # Fallback for retired 2017 NAICS-3 codes (e.g. 442-454 retail, 511,
    # 515) that pre-date the 2022 revision but still appear upstream:
    # use BED's bundled industry titles.
    bed = pd.read_parquet(BED)
    bed_titles = (
        bed[["naics3", "industry_name"]]
        .dropna()
        .drop_duplicates(subset="naics3")
        .set_index("naics3")["industry_name"]
        .to_dict()
    )
    wide["industry_name"] = wide["industry_name"].fillna(
        wide["naics"].map(bed_titles)
    )
    missing = wide.loc[wide["industry_name"].isna(), "naics"].tolist()
    if missing:
        print(f"[warn] no title resolved for codes: {missing}", file=sys.stderr)
        wide["industry_name"] = wide["industry_name"].fillna(wide["naics"])
    wide["sector_code"] = wide["naics"].map(sector_of)

    # Realized-use AEI columns: NAICS-3 z-scores for the canonical release.
    # Same filter pattern as code/phase8_automation_naics3.py:_aei_naics3.
    for path, zcol, newcol in (
        (AEI_USAGE, "usage_z", "AEI_usage"),
        (AEI_AUTO, "auto_share_z", "AEI_auto"),
    ):
        aei = pd.read_parquet(path)
        aei = aei[
            (aei["naics_level"] == "naics3") & (aei["release"] == AEI_RELEASE)
        ][["naics", zcol]].copy()
        aei["naics"] = aei["naics"].astype(str)
        aei = aei.rename(columns={zcol: newcol})
        wide = wide.merge(aei, on="naics", how="left")

    wide = wide.sort_values("AIOE", ascending=False, kind="stable").reset_index(drop=True)
    return wide


PREAMBLE_NOTE = r"""% Appendix C: NAICS-3 AI-exposure z-score table.
% Generated by code/paper_appendix_C_zscore_table.py from
%   data/processed/exposure_industry_long.parquet (5 ex-ante measures) +
%   data/processed/exposure_aei_{usage,automation}_industry.parquet (release
%   2026-03-24; the 2 realized-use AEI columns).
% Sorted by AIOE z-score descending; cells diverging red/white/green
% (clamp |z| = 2). Longtable repeats headers on every page.
%
% Required preamble (already present in draft.tex): \usepackage{longtable},
% \usepackage[table]{xcolor}, \usepackage{booktabs} (for \cmidrule).
% Wired in via \input{appendix_C_exposure_zscores}.
"""


def build_table(wide: pd.DataFrame) -> str:
    rows = []
    for _, r in wide.iterrows():
        cells = [
            f"{r['naics']}",
            latex_escape(shorten(str(r["industry_name"]))),
            f"{r['sector_code']}",
        ]
        for m in MEASURE_COLS:
            cells.append(fmt_cell(r[m]))
        rows.append(" & ".join(cells) + r" \\")
    body = "\n".join(rows)

    header_row = (
        r"\textbf{NAICS-3} & \textbf{Industry} & \textbf{Sector} & "
        + " & ".join(rf"\textbf{{{MEASURE_HEADERS[m]}}}" for m in MEASURE_COLS)
        + r" \\"
    )

    # Grouped super-header: ex-ante exposure vs realized-use AEI columns.
    n_total = 3 + len(MEASURE_COLS)
    ex_lo, ex_hi = 4, 3 + N_EXANTE
    aei_lo, aei_hi = ex_hi + 1, n_total
    group_header = (
        r"& & & "
        rf"\multicolumn{{{N_EXANTE}}}{{c}}{{\textbf{{Ex-ante exposure}}}} & "
        rf"\multicolumn{{{len(MEASURE_COLS) - N_EXANTE}}}{{c}}{{\textbf{{Realized (AEI)}}}} \\"
        "\n"
        rf"\cmidrule(lr){{{ex_lo}-{ex_hi}}}\cmidrule(lr){{{aei_lo}-{aei_hi}}}"
    )
    # Reused in \endfirsthead and \endhead.
    head_block = f"\\toprule\n{group_header}\n{header_row}\n\\midrule"
    colspec = "@{}l p{1.7in} c " + " ".join("r" for _ in MEASURE_COLS) + "@{}"

    sector_legend_lines = [
        f"{code}: {latex_escape(SECTOR_LABELS[code])}"
        for code in sorted(SECTOR_LABELS)
    ]
    sector_legend = "; ".join(sector_legend_lines)

    table = rf"""
\section{{NAICS-3 AI-exposure z-scores}}\label{{app:zscores}}

Table~\ref{{tab:appC_zscores}} reports the five ex-ante AI-exposure
measures together with the two realized-use AEI metrics --- usage
intensity and the automation share (Anthropic Economic Index, release
2026-03-24) --- at three-digit NAICS, z-scored within each measure across
the $n={len(wide)}$ industries with non-missing OEWS-2025 employment. Rows
are sorted by AIOE descending so the capability-family ordering is read top
to bottom; the AIIE column should track AIOE closely
($r \approx 0.97$ at NAICS-3), and any divergence between the
capability-family columns and SML/Webb is the visual expression of the
\S\ref{{sec:meas:agree}} finding that the measures are not
interchangeable. The two rightmost columns are \emph{{realized}} use,
conceptually distinct from the ex-ante measures (\S\ref{{sec:sub}}); they
have full NAICS-3 coverage. Cells are shaded on a diverging
red--white--green scale clamped at $|z| = 2$; the AIIE column shows a few
missing values (displayed as ---) for NAICS-3 industries not covered by
Felten's published industry index.

\textit{{Sector codes:}} {sector_legend}. Aggregated codes follow BLS
convention: Manufacturing (31--33), Retail (44--45), Transportation \&
warehousing (48--49).

\begin{{center}}
\footnotesize
\setlength{{\tabcolsep}}{{3pt}}
\renewcommand{{\arraystretch}}{{1.05}}
\begin{{longtable}}{{{colspec}}}
\caption{{NAICS-3 industries by AI-exposure z-score (sorted by AIOE
descending). Diverging color scale: red ($-$) to white ($0$) to green
($+$), clamped at $|z| = 2$. Ex-ante sources:
\texttt{{data/processed/exposure\_industry\_long.parquet}}, built by
\texttt{{code/build\_industry\_exposure.py}} from OEWS-2025
employment-share weighting. Realized-use AEI columns:
\texttt{{exposure\_aei\_usage\_industry.parquet}} /
\texttt{{exposure\_aei\_automation\_industry.parquet}}, built by
\texttt{{code/build\_aei\_industry\_usage.py}} /
\texttt{{code/build\_aei\_automation.py}} (release 2026-03-24), z-scored
within the same NAICS-3 industries.}}
\label{{tab:appC_zscores}} \\
{head_block}
\endfirsthead

\multicolumn{{{n_total}}}{{l}}{{\textit{{Table~\ref{{tab:appC_zscores}} continued from previous page.}}}} \\
{head_block}
\endhead

\midrule
\multicolumn{{{n_total}}}{{r}}{{\textit{{Continued on next page.}}}} \\
\endfoot

\bottomrule
\endlastfoot

{body}
\end{{longtable}}
\end{{center}}
"""
    return PREAMBLE_NOTE + "\n" + table


def main() -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    wide = load_wide()
    OUT.write_text(build_table(wide), encoding="utf-8")
    print(f"wrote {OUT.relative_to(ROOT)}  n={len(wide)}")


if __name__ == "__main__":
    main()
