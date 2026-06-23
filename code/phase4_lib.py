"""Phase 4 shared prep — the analysis panel + conventions.

EXPLORATORY (brief Phase 4): the central panel is US × NAICS-sector × month
(Path A). That is ~19 industries — cross-sectional exposure variation has very
few effective clusters, so every estimate here is descriptive/first-pass and
inference is reported with an explicit few-clusters caveat. Not final results.

Conventions:
  * unadjusted ('U') series; drop NONAICS (no exposure).
  * primary outcome log(HBA) = log(BA_HBA); secondary log(BA) = log(BA_BA).
  * ex-ante exposure cols already z-scored: AIOE, Eloundou_GPT, SML, Webb_AI
    (AIIE≈AIOE at 0.98 and absent at sector — represented by AIOE).
  * regime breaks: ChatGPT 2022-11, o3 2025-04.
"""

from __future__ import annotations

import pathlib

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
FIGS = ROOT / "paper" / "figures"
TABS = ROOT / "paper" / "tables"
FIGS.mkdir(parents=True, exist_ok=True)
TABS.mkdir(parents=True, exist_ok=True)

MEASURES = ["expo_z_AIOE", "expo_z_Eloundou_GPT", "expo_z_SML", "expo_z_Webb_AI"]
LABEL = {"expo_z_AIOE": "AIOE", "expo_z_Eloundou_GPT": "Eloundou GPT",
         "expo_z_SML": "SML", "expo_z_Webb_AI": "Webb",
         "AEI_usage": "AEI realized usage"}
COLOR = {"AIOE": "#1b4965", "Eloundou GPT": "#5fa8d3", "SML": "#c1666b",
         "Webb": "#e8a87c", "AEI realized usage": "#6a994e"}
CHATGPT = pd.Timestamp("2022-11-01")
O3 = pd.Timestamp("2025-04-01")


def load_panel() -> pd.DataFrame:
    d = pd.read_parquet(PROC / "bfs_national_with_exposure.parquet")
    d = d[(d.sa == "U") & (d.naics_sector != "NONAICS")].copy()
    d = d.dropna(subset=MEASURES)
    d["log_hba"] = np.log(d.BA_HBA.where(d.BA_HBA > 0))
    d["log_ba"] = np.log(d.BA_BA.where(d.BA_BA > 0))
    d = d.dropna(subset=["log_hba"])
    d["ym"] = d.date.dt.to_period("M").astype(str)
    d["post_chatgpt"] = (d.date >= CHATGPT).astype(int)
    d["post_o3"] = (d.date >= O3).astype(int)
    return d.sort_values(["naics_sector", "date"])


def add_aei_latest(d: pd.DataFrame) -> pd.DataFrame:
    """Attach latest-release AEI realized-usage z at sector (separate source)."""
    aei = pd.read_parquet(PROC / "exposure_aei_usage_industry.parquet")
    from build_industry_exposure import OEWS_SECTOR_TO_BFS
    a = aei[(aei.release == "release_2026_03_24")
            & (aei.naics_level == "sector")].copy()
    a["naics_sector"] = a.naics.map(OEWS_SECTOR_TO_BFS)
    a = a.dropna(subset=["naics_sector"])[["naics_sector", "usage_z"]]
    return d.merge(a.rename(columns={"usage_z": "AEI_usage"}),
                   on="naics_sector", how="left")


def prepost_change(d: pd.DataFrame, outcome: str = "log_hba",
                   pre=("2018-01", "2019-12"),
                   post=("2023-01", "2024-12")) -> pd.DataFrame:
    """Mean outcome in a clean pre vs post window, by sector.

    Windows deliberately exclude the 2020–21 BFS pandemic surge (pre ends
    2019-12) and the partial 2025–26 tail (post ends 2024-12) — the surge is
    industry-concentrated (Decker–Haltiwanger 2023) and would confound a raw
    pre→post difference.
    """
    pre_m = d[d.date.between(*map(pd.Timestamp, pre))]
    post_m = d[d.date.between(*map(pd.Timestamp, post))]
    g = (post_m.groupby("naics_sector")[outcome].mean()
         - pre_m.groupby("naics_sector")[outcome].mean()).rename("d_outcome")
    expo = d.groupby("naics_sector")[MEASURES].first()
    return g.to_frame().join(expo).dropna().reset_index()
