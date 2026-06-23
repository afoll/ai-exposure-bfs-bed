"""Phase 4b prep — national BFS at NAICS-3, joined to NAICS-3 exposure.

Source: bfs_weekly_naics3.parquet (US national weekly BA by NAICS-3, restated
to 2022 NAICS in the 2025 BFS Annual Update). We aggregate weekly → monthly
(sum) and join the five NAICS-3 ex-ante exposure z-scores plus the AEI
realized-usage and automation industry indices (latest release).

Output: bfs_naics3_month_with_exposure.parquet — Phase-4b workhorse panel
(~75 NAICS-3 industries × monthly, 2018-01 → latest). Mirrors
bfs_national_with_exposure but at NAICS-3 instead of sector (≈4× the
cross-sectional power).

NB: bfs_weekly_naics3 carries BA (all business applications) only — HBA / BF /
projected formations are not published at NAICS-3 in the public BFS. Flagged.
"""

from __future__ import annotations

import pathlib
import sys

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = pathlib.Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"

CHATGPT = pd.Timestamp("2022-11-01")
O3 = pd.Timestamp("2025-04-01")


def _regime(d):
    return pd.cut(d, bins=[pd.Timestamp.min, pd.Timestamp("2022-10-31"),
                           pd.Timestamp("2025-03-31"), pd.Timestamp.max],
                  labels=["pre_chatgpt", "chatgpt_era", "post_o3"])


def main():
    w = pd.read_parquet(PROC / "bfs_weekly_naics3.parquet").copy()
    w["naics3"] = w.naics3.astype(str).str.strip()
    w = w[w.naics3.str.fullmatch(r"\d{3}")]    # drop NFD aggregates
    w["ba"] = pd.to_numeric(w.ba, errors="coerce")
    w = w.dropna(subset=["ba"])
    w["month"] = w.date.values.astype("datetime64[M]")

    # weekly -> monthly sums; require at least 3 weeks per month
    g = (w.groupby(["naics3", "month"])
           .agg(ba_sum=("ba", "sum"), n_weeks=("ba", "size")).reset_index())
    g = g[g.n_weeks >= 3].copy()
    g["log_ba"] = np.log(g.ba_sum.where(g.ba_sum > 0))
    g = g.dropna(subset=["log_ba"]).rename(columns={"month": "date"})
    g["date"] = pd.to_datetime(g.date)
    g["regime"] = _regime(g.date)
    g["post_chatgpt"] = (g.date >= CHATGPT).astype(int)
    g["post_o3"] = (g.date >= O3).astype(int)
    g["ym"] = g.date.dt.to_period("M").astype(str)

    # join exposure (NAICS-3)
    ex = (pd.read_parquet(PROC / "exposure_industry_long.parquet")
            .query("naics_level=='naics3'")
            .pivot_table(index="naics", columns="measure", values="exposure_z")
            .reset_index().rename(columns={"naics": "naics3"}))
    ex.columns = [f"expo_z_{c}" if c != "naics3" else c for c in ex.columns]

    LATEST = "release_2026_03_24"
    aei_u = (pd.read_parquet(PROC / "exposure_aei_usage_industry.parquet")
             .query("release==@LATEST and naics_level=='naics3'")
             .rename(columns={"naics": "naics3",
                              "usage_z": "expo_z_AEI_usage"})
             [["naics3", "expo_z_AEI_usage"]])
    aei_a = (pd.read_parquet(PROC / "exposure_aei_automation_industry.parquet")
             .query("release==@LATEST and naics_level=='naics3'")
             .rename(columns={"naics": "naics3",
                              "auto_share_z": "expo_z_AEI_automation"})
             [["naics3", "expo_z_AEI_automation"]])

    out = (g.merge(ex, on="naics3", how="left")
             .merge(aei_u, on="naics3", how="left")
             .merge(aei_a, on="naics3", how="left"))
    out = out[out.date >= "2018-01-01"]
    out.to_parquet(PROC / "bfs_naics3_month_with_exposure.parquet", index=False)

    expo_cols = [c for c in out.columns if c.startswith("expo_z_")]
    print(f"  bfs_naics3_month_with_exposure: {out.shape}")
    print(f"  naics3 = {out.naics3.nunique()}  "
          f"dates {out.date.min():%Y-%m}..{out.date.max():%Y-%m}")
    cov = out[expo_cols].notna().all(axis=1).mean()
    print(f"  rows with all {len(expo_cols)} exposure cols: {cov:.0%}")
    print(f"  exposure cols: {expo_cols}")


if __name__ == "__main__":
    print("Phase 4b prep — NAICS-3 BFS panel + exposure:")
    main()
