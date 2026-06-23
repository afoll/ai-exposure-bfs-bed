"""Plotly prototype: §6 entry-margin scatters.

x = AI-exposure z-score (one of five measures, toggleable)
y = Δ log(NBF outcome): post-window mean − pre-window mean per industry
    (outcome toggleable; break-date toggleable)

The slope of the OLS fit on this scatter is the visual analog of the
§6 TWFE post-period coefficient. A flat slope is the headline null.

Toggleable dropdowns (top-right):
  Measure: AIOE | Eloundou-GPT | AIIE | SML | Webb
  Outcome × level:
    NAICS-3 BA (~79 industries)
    NAICS sector BA / HBA / WBA / PBF4Q (~19 industries each)
  Break date: post-ChatGPT (≥2022-11) | post-o3 (≥2025-04)

Output: data-viz/entry_margin_scatter.html
Run:    .venv/Scripts/python.exe data-viz/entry_margin_scatter.py
"""
from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.colors as pcolors
import plotly.graph_objects as go

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parent.parent
NAICS3_PARQ = ROOT / "data" / "processed" / "bfs_naics3_month_with_exposure.parquet"
SECTOR_PARQ = ROOT / "data" / "processed" / "bfs_national_with_exposure.parquet"
BED_PARQ = ROOT / "data" / "processed" / "bed_industry_quarterly.parquet"
OUT = ROOT / "data-viz" / "entry_margin_scatter.html"
SCRIPT_REL = "data-viz/entry_margin_scatter.py"
STAMP = datetime.now().strftime("%Y-%m-%d %H:%M")

PRE_START = "2018-01-01"
PRE_END = "2022-10-31"
CHATGPT_START = "2022-11-01"
CHATGPT_END = "2025-03-31"
O3_START = "2025-04-01"

MEASURES = ["AIOE", "Eloundou_GPT", "AIIE_published", "SML", "Webb_AI"]
MEASURE_LABELS = {
    "AIOE": "AIOE (Felten et al. 2021)",
    "Eloundou_GPT": "Eloundou-GPT (Eloundou et al. 2023)",
    "AIIE_published": "AIIE (Brynjolfsson SML-derived)",
    "SML": "SML (Brynjolfsson et al. 2018)",
    "Webb_AI": "Webb (Webb 2020)",
}

BREAKS = {
    "post_chatgpt": "post-ChatGPT (Nov 2022)",
    "post_o3": "post-o3 (Apr 2025)",
}

OUTCOME_DEFS = [
    dict(key="naics3_BA", level="naics3", col="ba_sum",
         label="NAICS-3 Business Applications (BA)"),
    dict(key="sector_BA", level="sector", col="BA_BA",
         label="NAICS sector — Business Applications (BA, total)"),
    dict(key="sector_HBA", level="sector", col="BA_HBA",
         label="NAICS sector — High-propensity Business Applications (HBA)"),
    dict(key="sector_WBA", level="sector", col="BA_WBA",
         label="NAICS sector — BA with Planned Wages (WBA)"),
    dict(key="sector_PBF4Q", level="sector", col="BF_PBF4Q",
         label="NAICS sector — Projected Business Formations, 4Q (PBF4Q)"),
]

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

SECTOR_ALIAS = {
    "NAICSMNF": "31-33",
    "NAICSRET": "44-45",
    "NAICSTW": "48-49",
    "NONAICS": "99",
}


def naics3_to_sector(code: str) -> str:
    d2 = code[:2]
    if d2 in {"31", "32", "33"}:
        return "31-33"
    if d2 in {"44", "45"}:
        return "44-45"
    if d2 in {"48", "49"}:
        return "48-49"
    return d2


def normalise_sector_code(raw: str) -> str:
    if raw in SECTOR_ALIAS:
        return SECTOR_ALIAS[raw]
    if raw.startswith("NAICS"):
        return raw[5:]
    return raw


def load_bed_labels() -> pd.DataFrame:
    bed = pd.read_parquet(BED_PARQ)
    cw = (
        bed[["naics3", "industry_name"]]
        .dropna()
        .drop_duplicates(subset="naics3")
    )
    cw["naics3"] = cw["naics3"].astype(str)
    return cw


def window_means(df: pd.DataFrame, id_col: str, val_col: str,
                  start: str, end: str | None) -> pd.Series:
    mask = df["date"] >= pd.Timestamp(start)
    if end is not None:
        mask &= df["date"] <= pd.Timestamp(end)
    sub = df[mask & df[val_col].notna() & (df[val_col] > 0)].copy()
    sub["logv"] = np.log(sub[val_col])
    return sub.groupby(id_col)["logv"].mean()


def build_naics3_records(bed_cw: pd.DataFrame) -> pd.DataFrame:
    df = pd.read_parquet(NAICS3_PARQ)
    df = df.rename(columns={"naics3": "id"})
    pre = window_means(df, "id", "ba_sum", PRE_START, PRE_END)
    post_cg = window_means(df, "id", "ba_sum", CHATGPT_START, CHATGPT_END)
    post_o3 = window_means(df, "id", "ba_sum", O3_START, None)
    expo = (
        df.groupby("id")[[f"expo_z_{m}" for m in MEASURES]]
        .first()
        .reset_index()
    )
    expo["sector_code"] = expo["id"].map(naics3_to_sector)
    expo["sector_label"] = expo["sector_code"].map(SECTOR_LABELS).fillna(expo["sector_code"])
    expo = expo.merge(bed_cw, left_on="id", right_on="naics3", how="left").drop(columns=["naics3"])
    expo["industry_name"] = expo["industry_name"].fillna(expo["id"])
    expo["dlog_post_chatgpt"] = post_cg.reindex(expo["id"]).to_numpy() - pre.reindex(expo["id"]).to_numpy()
    expo["dlog_post_o3"] = post_o3.reindex(expo["id"]).to_numpy() - pre.reindex(expo["id"]).to_numpy()
    expo["outcome_key"] = "naics3_BA"
    return expo


def build_sector_records() -> pd.DataFrame:
    df = pd.read_parquet(SECTOR_PARQ)
    df = df[df["sa"] == "A"].copy()
    df["id"] = df["naics_sector"].map(normalise_sector_code)
    out_rows = []
    for outcome in OUTCOME_DEFS:
        if outcome["level"] != "sector":
            continue
        col = outcome["col"]
        pre = window_means(df, "id", col, PRE_START, PRE_END)
        post_cg = window_means(df, "id", col, CHATGPT_START, CHATGPT_END)
        post_o3 = window_means(df, "id", col, O3_START, None)
        expo = (
            df.groupby("id")[[f"expo_z_{m}" for m in MEASURES if m != "AIIE_published"]]
            .first()
            .reset_index()
        )
        expo["expo_z_AIIE_published"] = np.nan
        expo["sector_code"] = expo["id"]
        expo["sector_label"] = expo["sector_code"].map(SECTOR_LABELS).fillna(expo["sector_code"])
        expo["industry_name"] = expo["sector_label"]
        expo["dlog_post_chatgpt"] = post_cg.reindex(expo["id"]).to_numpy() - pre.reindex(expo["id"]).to_numpy()
        expo["dlog_post_o3"] = post_o3.reindex(expo["id"]).to_numpy() - pre.reindex(expo["id"]).to_numpy()
        expo["outcome_key"] = outcome["key"]
        out_rows.append(expo)
    return pd.concat(out_rows, ignore_index=True)


def assemble() -> dict:
    bed_cw = load_bed_labels()
    n3 = build_naics3_records(bed_cw)
    sec = build_sector_records()
    full = pd.concat([n3, sec], ignore_index=True)

    sectors_sorted = sorted(set(full["sector_code"].dropna()))
    palette = pcolors.qualitative.Dark24
    sector_colors = {s: palette[i % len(palette)] for i, s in enumerate(sectors_sorted)}

    states = {}
    for outcome in OUTCOME_DEFS:
        for measure in MEASURES:
            for brk_key in BREAKS:
                sub = full[full["outcome_key"] == outcome["key"]].copy()
                x_col = f"expo_z_{measure}"
                y_col = f"dlog_{brk_key}"
                sub = sub.dropna(subset=[x_col, y_col])
                if len(sub) < 3:
                    states[f"{outcome['key']}|{measure}|{brk_key}"] = None
                    continue
                x = sub[x_col].to_numpy()
                y = sub[y_col].to_numpy()
                beta, alpha = np.polyfit(x, y, 1)
                y_hat = alpha + beta * x
                ss_res = np.sum((y - y_hat) ** 2)
                ss_tot = np.sum((y - y.mean()) ** 2)
                r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
                xline = np.array([x.min(), x.max()])
                yline = alpha + beta * xline
                colors = [sector_colors.get(s, "#888") for s in sub["sector_code"]]
                custom = [
                    [str(i), str(n), s_lab, float(yv), float(xv)]
                    for i, n, s_lab, yv, xv in zip(
                        sub["id"], sub["industry_name"], sub["sector_label"], y, x
                    )
                ]
                states[f"{outcome['key']}|{measure}|{brk_key}"] = dict(
                    x=x.tolist(),
                    y=y.tolist(),
                    colors=colors,
                    custom=custom,
                    n=int(len(sub)),
                    beta=float(beta),
                    alpha=float(alpha),
                    r2=float(r2),
                    xline=xline.tolist(),
                    yline=yline.tolist(),
                )
    return dict(
        states=states,
        sector_colors=sector_colors,
        sectors_sorted=sectors_sorted,
    )


def hover_template() -> str:
    return (
        "<b>%{customdata[1]}</b> (id %{customdata[0]})<br>"
        "Sector: %{customdata[2]}<br>"
        "Exposure z: %{customdata[4]:+.3f}<br>"
        "Δ log(outcome): %{customdata[3]:+.3f}"
        "<extra></extra>"
    )


def title_for(outcome_label: str, measure_label: str, brk_label: str,
              state: dict) -> str:
    head = (
        f"{outcome_label}<br>"
        f"<span style='font-size:13px;color:#333;'>"
        f"x = {measure_label} z-score &nbsp;|&nbsp; "
        f"y = Δ log(outcome) pre-ChatGPT → {brk_label} &nbsp;|&nbsp; "
        f"n = {state['n']}, OLS β = {state['beta']:+.3f}, "
        f"R² = {state['r2']:.3f}</span>"
    )
    return head


def build_figure(data: dict) -> go.Figure:
    states = data["states"]
    sector_colors = data["sector_colors"]
    sectors_sorted = data["sectors_sorted"]

    default_key = "naics3_BA|AIOE|post_o3"
    s0 = states[default_key]
    outcome_label = next(o["label"] for o in OUTCOME_DEFS if o["key"] == "naics3_BA")
    title = title_for(outcome_label, MEASURE_LABELS["AIOE"], BREAKS["post_o3"], s0)

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=s0["x"], y=s0["y"], mode="markers",
            marker=dict(color=s0["colors"], size=11, opacity=0.85,
                        line=dict(width=0.6, color="white")),
            customdata=s0["custom"],
            hovertemplate=hover_template(),
            name="industries",
            showlegend=False,
        )
    )
    fig.add_trace(
        go.Scatter(
            x=s0["xline"], y=s0["yline"], mode="lines",
            line=dict(color="#444", width=1.8, dash="solid"),
            hoverinfo="skip", name="OLS fit", showlegend=False,
        )
    )

    legend_handles = []
    for s in sectors_sorted:
        legend_handles.append(
            go.Scatter(
                x=[None], y=[None], mode="markers",
                marker=dict(color=sector_colors[s], size=10,
                            line=dict(width=0.6, color="white")),
                name=f"{s} {SECTOR_LABELS.get(s, s)}",
                showlegend=True, hoverinfo="skip",
            )
        )
    for h in legend_handles:
        fig.add_trace(h)

    fig.update_layout(
        title=dict(text=title, x=0.0, xanchor="left"),
        xaxis=dict(
            title=f"{MEASURE_LABELS['AIOE']} — z-score",
            zeroline=True, zerolinecolor="#bbbbbb", zerolinewidth=1,
            showgrid=False, showline=True, linecolor="#444444",
        ),
        yaxis=dict(
            title=f"Δ log(outcome): pre-ChatGPT → {BREAKS['post_o3']}",
            zeroline=True, zerolinecolor="#bbbbbb", zerolinewidth=1,
            showgrid=False, showline=True, linecolor="#444444",
        ),
        plot_bgcolor="white", paper_bgcolor="white",
        width=1100, height=720,
        margin=dict(l=80, r=240, t=130, b=70),
        font=dict(family="Helvetica, Arial, sans-serif", size=12),
        legend=dict(
            title=dict(text="2-digit NAICS sector"),
            font=dict(size=10), itemsizing="constant",
            bgcolor="rgba(255,255,255,0.85)",
            x=1.02, y=1.0, xanchor="left", yanchor="top",
        ),
    )
    return fig


def render_dropdowns_html() -> str:
    def opts(items, selected=None):
        return "".join(
            f'<option value="{v}"{" selected" if v == selected else ""}>{lab}</option>'
            for v, lab in items
        )

    outcome_items = [(o["key"], o["label"]) for o in OUTCOME_DEFS]
    measure_items = [(m, MEASURE_LABELS[m]) for m in MEASURES]
    break_items = [(k, v) for k, v in BREAKS.items()]

    return f"""
<div id="controls" style="font-family:Helvetica,Arial,sans-serif;
     max-width:1100px;margin:14px auto 4px auto;padding:10px 14px;
     background:#f6f6f6;border:1px solid #e0e0e0;border-radius:6px;
     display:flex;gap:18px;flex-wrap:wrap;align-items:center;font-size:12px;">
  <div><b>Outcome × level:</b>
    <select id="sel-outcome" style="margin-left:6px;">
      {opts(outcome_items, "naics3_BA")}
    </select>
  </div>
  <div><b>Exposure measure (x):</b>
    <select id="sel-measure" style="margin-left:6px;">
      {opts(measure_items, "AIOE")}
    </select>
  </div>
  <div><b>Break (post window):</b>
    <select id="sel-break" style="margin-left:6px;">
      {opts(break_items, "post_o3")}
    </select>
  </div>
</div>
"""


def footer_html(n_states: int) -> str:
    footnotes = [
        "Data sources: <code>data/processed/bfs_naics3_month_with_exposure.parquet</code> "
        "(NAICS-3 BA) and <code>data/processed/bfs_national_with_exposure.parquet</code> "
        "(NAICS-sector BA/HBA/WBA/PBF4Q, seasonally adjusted). Exposure z-scores "
        "from <code>code/build_industry_exposure.py</code>.",
        "Δ log(outcome) is the difference between mean log monthly outcome in the "
        f"post window and mean log monthly outcome in the pre window (pre = "
        f"{PRE_START[:7]} → {PRE_END[:7]}). Months with outcome = 0 are dropped "
        "before logging; an industry is included only if both windows have ≥1 "
        "valid observation.",
        "Post windows: post-ChatGPT = "
        f"{CHATGPT_START[:7]} → {CHATGPT_END[:7]}; post-o3 = {O3_START[:7]} onward.",
        "OLS fit is the unweighted univariate regression of y on x for the displayed "
        "industries. The slope β here is the <em>cross-sectional</em> analog of the "
        "panel TWFE post-break coefficient in §6 — both ask whether AI-exposed "
        "industries grew differently from less-exposed industries — but the two are "
        "not numerically identical: the panel estimator (see <code>code/phase4b_naics3.py</code> "
        "and <code>phase4c_outcome_robustness.py</code>) partials out month fixed "
        "effects within industry, while the scatter collapses each industry to a "
        "single pre/post difference and pools across months. Both nulls deliver the "
        "same substantive reading: AI exposure does not predict cross-industry "
        "differential growth in business formation beyond the national common shock "
        "absorbed by month FE (§6.3, lines 886–892).",
        "Caveat: the pre window includes the 2020–21 COVID trough. The §6 robustness "
        "in <code>code/phase4b_naics3.py</code> includes a drop-2020–21 column; this "
        "prototype does not yet expose a COVID-drop toggle (add if useful).",
        "AIIE is published at NAICS-3 only; selecting AIIE with a NAICS-sector outcome "
        "yields no fit (the state is dropped). Capability-family AIOE and Eloundou are "
        "available at both levels.",
    ]
    body = "".join(f"<li>{f}</li>" for f in footnotes)
    return (
        '<div style="font-family:Helvetica,Arial,sans-serif;font-size:12px;'
        'color:#333;max-width:1100px;margin:18px auto 30px auto;padding:0 24px;">'
        f"<ul style=\"padding-left:18px;line-height:1.45;\">{body}</ul>"
        f'<p style="color:#888;font-size:10.5px;margin-top:14px;">'
        f"{n_states} pre-computed states. Generated {STAMP} by "
        f"<code>{SCRIPT_REL}</code></p></div>"
    )


def main() -> None:
    OUT.parent.mkdir(exist_ok=True)
    data = assemble()
    fig = build_figure(data)

    payload = {
        "states": data["states"],
        "outcome_labels": {o["key"]: o["label"] for o in OUTCOME_DEFS},
        "measure_labels": MEASURE_LABELS,
        "break_labels": BREAKS,
    }
    payload_json = json.dumps(payload)

    plot_html = fig.to_html(include_plotlyjs="cdn", full_html=False,
                            div_id="plot")
    controls_html = render_dropdowns_html()

    script = """
<script>
(function() {
  const PAYLOAD = __PAYLOAD__;
  const plot = document.getElementById("plot");
  const selOutcome = document.getElementById("sel-outcome");
  const selMeasure = document.getElementById("sel-measure");
  const selBreak = document.getElementById("sel-break");

  function update() {
    const okey = selOutcome.value;
    const mkey = selMeasure.value;
    const bkey = selBreak.value;
    const key = okey + "|" + mkey + "|" + bkey;
    const s = PAYLOAD.states[key];
    const titleHead = PAYLOAD.outcome_labels[okey];
    const measureLab = PAYLOAD.measure_labels[mkey];
    const breakLab = PAYLOAD.break_labels[bkey];
    const xAxis = measureLab + " — z-score";
    const yAxis = "Δ log(outcome): pre-ChatGPT → " + breakLab;
    if (!s) {
      Plotly.restyle(plot, {x: [[]], y: [[]], "marker.color": [[]],
                            customdata: [[]]}, [0]);
      Plotly.restyle(plot, {x: [[]], y: [[]]}, [1]);
      Plotly.relayout(plot, {
        "title.text": titleHead + "<br><span style='font-size:13px;color:#a33;'>"
                       + "No data for measure=" + mkey + " at this level "
                       + "(AIIE is NAICS-3 only).</span>",
        "xaxis.title.text": xAxis,
        "yaxis.title.text": yAxis
      });
      return;
    }
    Plotly.restyle(plot, {
      x: [s.x], y: [s.y],
      "marker.color": [s.colors],
      customdata: [s.custom]
    }, [0]);
    Plotly.restyle(plot, {x: [s.xline], y: [s.yline]}, [1]);
    const sign = s.beta >= 0 ? "+" : "";
    const title = titleHead + "<br><span style='font-size:13px;color:#333;'>"
                  + "x = " + measureLab + " z-score &nbsp;|&nbsp; "
                  + "y = Δ log(outcome) pre-ChatGPT → " + breakLab
                  + " &nbsp;|&nbsp; n = " + s.n
                  + ", OLS β = " + sign + s.beta.toFixed(3)
                  + ", R² = " + s.r2.toFixed(3) + "</span>";
    Plotly.relayout(plot, {
      "title.text": title,
      "xaxis.title.text": xAxis,
      "yaxis.title.text": yAxis
    });
  }

  selOutcome.addEventListener("change", update);
  selMeasure.addEventListener("change", update);
  selBreak.addEventListener("change", update);
})();
</script>
"""
    script = script.replace("__PAYLOAD__", payload_json)

    n_valid = sum(1 for v in data["states"].values() if v is not None)
    html = (
        "<!doctype html><html><head><meta charset='utf-8'>"
        "<title>Entry-margin scatter prototype (§6)</title></head>"
        '<body style="background:white;margin:0;padding:0;">'
        f"{controls_html}{plot_html}{script}{footer_html(n_valid)}"
        "</body></html>"
    )
    OUT.write_text(html, encoding="utf-8")
    print(f"wrote {OUT.relative_to(ROOT)}  states={n_valid}")


if __name__ == "__main__":
    main()
