"""Phase 3 — AEI realized-usage rolled to NAICS industry (brief Phase-3 step 3).

AEI is the *realized-usage* comparator, NOT a 5th ex-ante measure — kept in a
separate file so the ex-ante/realized distinction (the research question) is
never blurred. We push it through the SAME occupation→industry pipeline as the
ex-ante measures so the Phase-4 horse-race is unit-comparable.

Construction (user-ruled 2026-05-18: employment-share split; **cross-release
reconciliation 2026-05-18**):
  AEI O*NET-task usage share (US national, per release)
   → DROP non-task buckets ('none','not_classified',blank) and RENORMALIZE
     remaining shares to 100 — so every release has the same base
     (classified task usage); 2025-09 'junk' was 17%, 2026 ~13%, rel-1 0.5%.
   → ONE FIXED task→SOC map = O*NET 30.0 Task Statements, text-normalized,
     for ALL releases (NOT the per-release onet_task_statements, which drift
     between SOC-2010 in the 2025 reports and SOC-2018 in the 2026 reports —
     the cause of the spurious cross-release instability). O*NET 30.0 is
     SOC-2019/18, matching OEWS-M2025 and the AIOE/Eloundou builds; gives a
     stable ~83% text match every release.
   → a task's usage split across its occupations by OEWS national employment
   → occupation usage U_soc summed over tasks
   → industry usage = Σ_soc emp(soc,naics)·U_soc / Σ_soc emp(soc,naics)
     (OEWS-2025, sector + NAICS-3) → z within (release, naics_level).

Releases with a usable US task-usage source: 2025-02-10 (onet_task_mappings),
2025-09-15 / 2026-01-15 / 2026-03-24 (raw_claude_ai, facet=onet_task, geo US).
2025-03-27 has no clean national task-usage file in this layout — skipped.
Caveats: Claude-only demand-side signal; task→SOC by text join (~83%);
many-to-many task↔occupation handled by the employment split above.
"""

from __future__ import annotations

import glob
import pathlib
import re
import sys

import pandas as pd

sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # Windows cp1252

ROOT = pathlib.Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
AEI = ROOT / "data" / "raw" / "aei" / "EconomicIndex"

RELEASES = {  # release dir -> (window date for the panel)
    "release_2025_02_10": "2025-01-01",
    "release_2025_09_15": "2025-08-01",
    "release_2026_01_15": "2025-11-01",
    "release_2026_03_24": "2026-02-01",
}


JUNK = {"none", "not_classified", "not classified", "", " ", "nan"}


def _norm(s: pd.Series) -> pd.Series:
    return (s.astype(str).str.lower().str.strip()
            .str.replace(r"\s+", " ", regex=True)
            .str.replace(r"\.+$", "", regex=True))


def _z(s: pd.Series) -> pd.Series:
    return (s - s.mean()) / s.std(ddof=0)


def _task_usage(rel: str) -> pd.DataFrame | None:
    """US national task usage share -> columns [task, usage]."""
    d = AEI / rel
    m = list(d.glob("**/onet_task_mappings.csv"))
    if m:
        t = pd.read_csv(m[0]).rename(columns={"task_name": "task",
                                              "pct": "usage"})
        return t[["task", "usage"]]
    raw = (list(d.glob("**/aei_raw_claude_ai*.csv"))
           or list(d.glob("**/aei_enriched_claude_ai*.csv")))
    if not raw:
        return None
    r = pd.read_csv(raw[0])
    r = r[(r.facet == "onet_task") & (r.geography == "country")
          & (r.geo_id.astype(str) == "US") & (r.variable == "onet_task_pct")]
    return r.rename(columns={"cluster_name": "task",
                             "value": "usage"})[["task", "usage"]]


def _task_to_soc() -> pd.DataFrame:
    """ONE fixed task→SOC map = O*NET 30.0 (same for every release).

    Using each release's own onet_task_statements drifted the SOC vintage
    (2010↔2018) across reports and produced spurious cross-release swings;
    a single fixed O*NET-30.0 map removes that confound.
    """
    ts = pd.read_csv(ROOT / "data" / "raw" / "onet" / "db_30_0_text"
                     / "Task Statements.txt", sep="\t")
    ts = ts.rename(columns={"O*NET-SOC Code": "onet_soc", "Task": "task"})
    ts["task_norm"] = _norm(ts.task)
    ts["soc"] = ts.onet_soc.astype(str).str.split(".").str[0]
    return ts[["task_norm", "soc"]].drop_duplicates()


def main() -> None:
    oews = pd.read_parquet(PROC / "oews_emp_industry_occ.parquet")
    oews = oews[oews.vintage == "2025"]
    nat_emp = (oews[oews.naics_level == "sector"]
               .groupby("soc", as_index=False).emp.sum()
               .rename(columns={"emp": "nat_emp"}))

    task2soc = _task_to_soc()  # one fixed map for every release

    out = []
    for rel, date in RELEASES.items():
        tu = _task_usage(rel)
        if tu is None or tu.empty:
            print(f"  {rel}: no usable task-usage source — skipped")
            continue
        tu["task_norm"] = _norm(tu.task)
        tu["usage"] = pd.to_numeric(tu.usage, errors="coerce")
        tu = tu.dropna(subset=["usage"])
        # drop non-task buckets, then renormalise to 100 (consistent base)
        before = tu.usage.sum()
        tu = tu[~tu.task_norm.isin(JUNK)]
        junk_share = 1 - tu.usage.sum() / before
        tu = tu.groupby("task_norm", as_index=False).usage.sum()
        tu["usage"] = 100 * tu.usage / tu.usage.sum()

        t2s = task2soc.merge(nat_emp, on="soc", how="left")
        t2s["nat_emp"] = t2s.nat_emp.fillna(0.0)
        j = tu.merge(t2s, on="task_norm", how="inner")
        matched = j.task_norm.nunique() / tu.task_norm.nunique()

        # split each task's usage across its occupations by national employment
        denom = j.groupby("task_norm").nat_emp.transform("sum")
        # tasks whose SOCs have zero OEWS emp -> equal split fallback
        eq = j.groupby("task_norm").soc.transform("size")
        j["alloc"] = j.usage * (j.nat_emp / denom).where(denom > 0, 1.0 / eq)
        u_soc = j.groupby("soc", as_index=False).alloc.sum().rename(
            columns={"alloc": "u_soc"})

        for level in ["sector", "naics3"]:
            emp = oews[oews.naics_level == level][["naics", "soc", "emp"]]
            mm = emp.merge(u_soc, on="soc", how="inner")
            g = (mm.groupby("naics")
                   .apply(lambda x: (x.emp * x.u_soc).sum() / x.emp.sum(),
                          include_groups=False)
                   .rename("usage").reset_index())
            if level == "naics3":
                g["naics"] = g.naics.str[:3]
            g["release"] = rel
            g["date"] = pd.Timestamp(date)
            g["naics_level"] = level
            out.append(g)
        print(f"  {rel}: junk dropped {junk_share:.0%}, "
              f"task-text match {matched:.0%}, "
              f"{u_soc.soc.nunique()} SOC with usage")

    aei = pd.concat(out, ignore_index=True)
    aei["usage_z"] = aei.groupby(["release", "naics_level"]).usage.transform(_z)
    aei.to_parquet(PROC / "exposure_aei_usage_industry.parquet", index=False)
    print(f"\n  exposure_aei_usage_industry: {aei.shape} "
          f"releases={aei.release.nunique()}")

    # ---- horse-race preview: realized AEI usage vs each ex-ante measure ----
    latest = aei[(aei.release == "release_2026_03_24")
                 & (aei.naics_level == "naics3")][["naics", "usage_z"]]
    ex = pd.read_parquet(PROC / "exposure_industry_long.parquet")
    ex = ex[ex.naics_level == "naics3"].pivot_table(
        index="naics", columns="measure", values="exposure_z")
    comp = ex.join(latest.set_index("naics").rename(
        columns={"usage_z": "AEI_usage_2026_02"}), how="inner")
    corr = comp.corr()["AEI_usage_2026_02"].drop("AEI_usage_2026_02").round(3)
    corr.to_csv(PROC / "aei_vs_exante_correlation.csv")
    print("\n  Realized AEI usage (Feb-2026) vs ex-ante exposure, NAICS-3 "
          f"Pearson r (n={comp.dropna().shape[0]}):")
    print(corr.to_string())


if __name__ == "__main__":
    print("Building AEI realized-usage industry index (employment-share split):")
    main()
    print("\nDone -> data/processed/  (kept separate from the ex-ante matrix)")
