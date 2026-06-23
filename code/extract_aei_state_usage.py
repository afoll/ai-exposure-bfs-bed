"""Phase 3 — AEI state-level usage extract (unblocked; state x snapshot).

AEI state-level usage exists in only 3 releases (others have no geography):
  * 2025-09-15  window 2025-08-04..08-11  facet 'state_us'      geo_id = 'CA'
  * 2026-01-15  window 2025-11-13..11-20  facet 'country-state'  geo_id = 'US-CA'
  * 2026-03-24  window 2026-02-05..02-12  facet 'country-state'  geo_id = 'US-CA'

Headline measure: level-0 'usage_pct' = the state's share (%) of US Claude.ai
usage in that week (and 'usage_count'). This is a STATE x 3-SNAPSHOT series,
not monthly — AEI sampling caveats (single platform, one-week windows, share
not per-capita) are documented in RESULTS. We attach it to the BFS state-month
panel only on the exact window months; no interpolation.
"""

from __future__ import annotations

import pathlib

import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
AEI = ROOT / "data" / "raw" / "aei" / "EconomicIndex"
PROC = ROOT / "data" / "processed"

RELEASES = [
    ("2025_09_15", "intermediate/aei_raw_claude_ai_2025-08-04_to_2025-08-11.csv",
     "state_us"),
    ("2026_01_15", "intermediate/aei_raw_claude_ai_2025-11-13_to_2025-11-20.csv",
     "country-state"),
    ("2026_03_24", "aei_raw_claude_ai_2026-02-05_to_2026-02-12.csv",
     "country-state"),
]


def _extract(rel: str, relpath: str, facet: str) -> pd.DataFrame:
    df = pd.read_csv(AEI / f"release_{rel}" / "data" / relpath)
    d = df[(df.facet == facet) & (df.level.astype(str) == "0")
           & (df.variable.isin(["usage_pct", "usage_count"]))].copy()
    if facet == "country-state":
        d = d[d.geo_id.astype(str).str.startswith("US-")]
        d["state"] = d.geo_id.str.slice(3)
    else:
        d["state"] = d.geo_id.astype(str)
    d = d[~d.state.isin(["not_classified", ""])]
    wide = (d.pivot_table(index=["state", "date_start", "date_end"],
                          columns="variable", values="value")
            .reset_index().rename_axis(columns=None))
    wide["release"] = rel
    wide["date_start"] = pd.to_datetime(wide.date_start)
    wide["window_month"] = wide.date_start.values.astype("datetime64[M]")
    # within-snapshot z of the usage share (comparable across releases)
    wide["usage_pct_z"] = ((wide.usage_pct - wide.usage_pct.mean())
                           / wide.usage_pct.std(ddof=0))
    return wide


def main() -> None:
    out = pd.concat([_extract(*r) for r in RELEASES], ignore_index=True)
    out = out.sort_values(["release", "state"])
    out.to_parquet(PROC / "aei_state_usage.parquet", index=False)
    print(f"  aei_state_usage: {out.shape} | releases={sorted(out.release.unique())} "
          f"| states/release={out.groupby('release').state.nunique().to_dict()}")

    # attach to BFS state-month panel on exact window months only
    bfs = pd.read_parquet(PROC / "bfs_state_month.parquet")
    m = out.rename(columns={"window_month": "date"})[
        ["state", "date", "usage_pct", "usage_count", "usage_pct_z", "release"]]
    merged = bfs.merge(m, left_on=["geo", "date"], right_on=["state", "date"],
                       how="left").drop(columns="state")
    n = merged.usage_pct.notna().sum()
    merged.to_parquet(PROC / "bfs_state_month_with_aei.parquet", index=False)
    print(f"  bfs_state_month_with_aei: {merged.shape} "
          f"({n} rows carry AEI usage — 3 snapshot months x states)")


if __name__ == "__main__":
    print("Extracting AEI state usage (unblocked):")
    main()
    print("Done -> data/processed/")
