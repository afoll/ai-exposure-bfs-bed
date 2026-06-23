"""Phase 3 — build the BFS/BDS analysis panels (unblocked: no OEWS needed).

DATA CONSTRAINT (discovered 2026-05-18, see RESULTS/DECISIONS): the public
monthly BFS does NOT publish state x industry. It publishes
  (a) US x NAICS-sector x month   -> national industry panel  [workhorse]
  (b) state x ALL-industry x month -> state panel              [AEI-geo merge]
plus weekly NAICS-3 (national). State x industry firm formation exists only
annually via BDS (firm/estab births, lagged, 'D'-suppressed cells).

So the brief's literal "state x NAICS x month" panel is infeasible from public
BFS. This module builds the feasible set; the central-artifact redefinition is
a user check-in (raised separately). All outputs -> data/processed/.

Regime breakpoints (brief): pre-ChatGPT < 2022-11; ChatGPT 2022-11..2025-03;
post-o3 >= 2025-04.
"""

from __future__ import annotations

import pathlib

import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROC = ROOT / "data" / "processed"
PROC.mkdir(parents=True, exist_ok=True)

MONTHS = ["jan", "feb", "mar", "apr", "may", "jun",
          "jul", "aug", "sep", "oct", "nov", "dec"]
PANEL_START = "2018-01"  # brief: Jan 2018 -> latest BFS


def _regime(d: pd.Series) -> pd.Series:
    return pd.cut(
        d,
        bins=[pd.Timestamp.min, pd.Timestamp("2022-10-31"),
              pd.Timestamp("2025-03-31"), pd.Timestamp.max],
        labels=["pre_chatgpt", "chatgpt_era", "post_o3"],
    )


def _melt_bfs(df: pd.DataFrame) -> pd.DataFrame:
    """Wide (year + jan..dec) -> long monthly with a real date column."""
    long = df.melt(
        id_vars=["sa", "naics_sector", "series", "geo", "year"],
        value_vars=MONTHS, var_name="mon", value_name="value",
    )
    mnum = {m: i for i, m in enumerate(MONTHS, 1)}
    long["date"] = pd.to_datetime(
        dict(year=long.year, month=long.mon.map(mnum), day=1))
    long["value"] = pd.to_numeric(long.value, errors="coerce")
    long = long.dropna(subset=["value"])
    # (geo, naics_sector, sa, date, series) is unique -> plain pivot
    wide = (long.pivot(
        index=["geo", "naics_sector", "sa", "date"],
        columns="series", values="value").reset_index()
        .rename_axis(columns=None))
    wide = wide[wide.date >= PANEL_START].copy()
    wide["regime"] = _regime(wide.date)
    return wide.sort_values(["geo", "naics_sector", "sa", "date"])


def build_bfs() -> None:
    b = pd.read_csv(RAW / "bfs" / "bfs_monthly.csv")

    # (a) national industry panel: US x NAICS-sector x month
    nat = b[(b.geo == "US") & (b.naics_sector != "TOTAL")]
    nat = _melt_bfs(nat)
    nat.to_parquet(PROC / "bfs_national_naics_month.parquet", index=False)
    print(f"  bfs_national_naics_month: {nat.shape} "
          f"{nat.date.min():%Y-%m}..{nat.date.max():%Y-%m} "
          f"sectors={nat.naics_sector.nunique()}")

    # (b) state panel: state x ALL-industry x month
    st = b[(b.geo != "US") & (b.naics_sector == "TOTAL")]
    st = _melt_bfs(st)
    st.to_parquet(PROC / "bfs_state_month.parquet", index=False)
    print(f"  bfs_state_month: {st.shape} "
          f"{st.date.min():%Y-%m}..{st.date.max():%Y-%m} "
          f"geos={st.geo.nunique()}")

    # national totals (US x TOTAL) for sanity-checking against published figures
    tot = _melt_bfs(b[(b.geo == "US") & (b.naics_sector == "TOTAL")])
    tot.to_parquet(PROC / "bfs_national_total_month.parquet", index=False)
    print(f"  bfs_national_total_month: {tot.shape}")


def build_bfs_weekly_naics3() -> None:
    """National NAICS-3 weekly (finer industry; restated to 2022 NAICS)."""
    w = pd.read_csv(RAW / "bfs" / "bfs_weekly_naics3.csv")
    wk = [c for c in w.columns if c[:4].isdigit() and "w" in c]
    long = w.melt(id_vars=["naics3", "description"], value_vars=wk,
                  var_name="yw", value_name="ba")
    yr = long.yw.str[:4].astype(int)
    wknum = long.yw.str[5:].astype(int)
    # ISO-week Monday
    long["date"] = pd.to_datetime(
        yr.astype(str) + "-W" + wknum.astype(str).str.zfill(2) + "-1",
        format="%G-W%V-%u", errors="coerce")
    long = long.dropna(subset=["date", "ba"])
    long = long[long.date >= PANEL_START].copy()
    long["regime"] = _regime(long.date)
    long.to_parquet(PROC / "bfs_weekly_naics3.parquet", index=False)
    print(f"  bfs_weekly_naics3: {long.shape} "
          f"{long.date.min():%Y-%m-%d}..{long.date.max():%Y-%m-%d} "
          f"naics3={long.naics3.nunique()}")


def build_bds_state_sector() -> None:
    """Annual state x sector firm/estab births — only state x industry source."""
    bs = pd.read_csv(RAW / "bds" / "bds2022_state_sector.csv",
                     na_values=["D", "S", "N", "(D)", "(S)"])
    keep = ["year", "st", "sector", "firms", "estabs",
            "estabs_entry", "estabs_entry_rate", "job_creation_births"]
    bs = bs[keep]
    bs = bs[bs.year >= 2010]  # keep a usable modern window
    bs.to_parquet(PROC / "bds_state_sector_annual.parquet", index=False)
    print(f"  bds_state_sector_annual: {bs.shape} "
          f"{bs.year.min()}..{bs.year.max()} "
          f"states={bs.st.nunique()} sectors={bs.sector.nunique()} "
          f"(D-suppressed cells -> NaN)")


if __name__ == "__main__":
    print("Building Phase 3 panels (OEWS not required):")
    build_bfs()
    build_bfs_weekly_naics3()
    build_bds_state_sector()
    print("Done -> data/processed/")
