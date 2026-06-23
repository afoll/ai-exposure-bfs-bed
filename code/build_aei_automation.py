"""Phase 5 — AEI task-substitution (automation) share rolled to NAICS.

Hypothesis (user, 2026-05-18): does task-based *substitution* (Claude doing
the task with minimal human involvement) associate with a more dynamic firm
life cycle? This builds the regressor; the formation-side test is phase5_*.

Anthropic collaboration taxonomy:
  automation  = {directive, feedback loop}
  augmentation = {learning, task iteration, validation}
  (none / not_classified excluded)

Data note (honest limitation): the task×collaboration cross
(`onet_task::collaboration`) is published **global-only** — Anthropic does not
give it per US. So a task's automation propensity is global-pooled; the US
*industry* variation comes from the US task-usage mix (which we do have at US)
and US OEWS employment composition — the same task→occ→industry logic as the
ex-ante measures. Releases with the cross: 2025-09, 2026-01, 2026-03.

Pipeline: per task automation_share = auto/(auto+augment) from global
onet_task_collaboration_count → weight by that task's US usage share (same
release) → O*NET-30 task→SOC → OEWS-2025 employment-weight to NAICS sector +
NAICS-3 → z within (release, level). Output kept separate from ex-ante matrix.
"""

from __future__ import annotations

import glob
import pathlib
import sys

import pandas as pd

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = pathlib.Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
AEI = ROOT / "data" / "raw" / "aei" / "EconomicIndex"
ONET = ROOT / "data" / "raw" / "onet" / "db_30_0_text"

AUTO = {"directive", "feedback loop"}
AUGM = {"learning", "task iteration", "validation"}
RELEASES = {"release_2025_09_15": "2025-08-01",
            "release_2026_01_15": "2025-11-01",
            "release_2026_03_24": "2026-02-01"}


def _norm(s: pd.Series) -> pd.Series:
    return (s.astype(str).str.lower().str.strip()
            .str.replace(r"\s+", " ", regex=True)
            .str.replace(r"\.+$", "", regex=True))


def _z(s):
    return (s - s.mean()) / s.std(ddof=0)


def _raw(rel):
    g = glob.glob(f"{AEI}/{rel}/**/aei_raw_claude_ai*.csv", recursive=True)
    return pd.read_csv(g[0])


def task_automation_share(rel) -> pd.DataFrame:
    """global onet_task::collaboration -> [task_norm, auto_share]."""
    d = _raw(rel)
    s = d[(d.facet == "onet_task::collaboration")
          & (d.variable == "onet_task_collaboration_count")].copy()
    parts = s.cluster_name.astype(str).str.rsplit("::", n=1, expand=True)
    s["task"] = parts[0]
    s["mode"] = parts[1].str.strip().str.lower()
    s["val"] = pd.to_numeric(s.value, errors="coerce").fillna(0.0)
    s = s[s["mode"].isin(AUTO | AUGM)]
    s["task_norm"] = _norm(s.task)
    g = s.pivot_table(index="task_norm", columns="mode", values="val",
                       aggfunc="sum").fillna(0.0)
    auto = g.reindex(columns=list(AUTO), fill_value=0).sum(axis=1)
    aug = g.reindex(columns=list(AUGM), fill_value=0).sum(axis=1)
    tot = auto + aug
    return (auto[tot > 0] / tot[tot > 0]).rename("auto_share").reset_index()


def us_task_usage(rel) -> pd.DataFrame:
    d = _raw(rel)
    u = d[(d.facet == "onet_task") & (d.geography == "country")
          & (d.geo_id.astype(str) == "US") & (d.variable == "onet_task_pct")]
    u = u.rename(columns={"cluster_name": "task", "value": "usage"})
    u = u[["task", "usage"]].copy()
    u["task_norm"] = _norm(u.task)
    u["usage"] = pd.to_numeric(u.usage, errors="coerce")
    u = u[~u.task_norm.isin(["none", "not_classified", "", " ", "nan"])]
    return u.dropna(subset=["usage"]).groupby("task_norm",
                                              as_index=False).usage.sum()


def task_to_soc() -> pd.DataFrame:
    ts = pd.read_csv(ONET / "Task Statements.txt", sep="\t").rename(
        columns={"O*NET-SOC Code": "onet_soc", "Task": "task"})
    ts["task_norm"] = _norm(ts.task)
    ts["soc"] = ts.onet_soc.astype(str).str.split(".").str[0]
    return ts[["task_norm", "soc"]].drop_duplicates()


def main() -> None:
    oews = pd.read_parquet(PROC / "oews_emp_industry_occ.parquet")
    oews = oews[oews.vintage == "2025"]
    t2s = task_to_soc()

    out = []
    for rel, date in RELEASES.items():
        a = task_automation_share(rel)
        u = us_task_usage(rel)
        m = a.merge(u, on="task_norm", how="inner").merge(
            t2s, on="task_norm", how="inner")
        # occupation substitution intensity = usage-weighted automation share
        occ = (m.groupby("soc")
                 .apply(lambda d: (d.auto_share * d.usage).sum()
                        / d.usage.sum(), include_groups=False)
                 .rename("auto_soc").reset_index())
        for level in ["sector", "naics3"]:
            emp = oews[oews.naics_level == level][["naics", "soc", "emp"]]
            mm = emp.merge(occ, on="soc", how="inner")
            g = (mm.groupby("naics")
                   .apply(lambda x: (x.emp * x.auto_soc).sum() / x.emp.sum(),
                          include_groups=False)
                   .rename("auto_share").reset_index())
            if level == "naics3":
                g["naics"] = g.naics.str[:3]
            g["release"] = rel
            g["date"] = pd.Timestamp(date)
            g["naics_level"] = level
            out.append(g)
        print(f"  {rel}: tasks w/ auto-share={len(a)}, "
              f"US-usage match={m.task_norm.nunique()}, "
              f"mean auto_share={occ.auto_soc.mean():.2f}")

    res = pd.concat(out, ignore_index=True)
    res["auto_share_z"] = res.groupby(
        ["release", "naics_level"]).auto_share.transform(_z)
    res.to_parquet(PROC / "exposure_aei_automation_industry.parquet",
                   index=False)
    print(f"\n  exposure_aei_automation_industry: {res.shape} "
          f"releases={res.release.nunique()}")
    latest = res[(res.release == "release_2026_03_24")
                 & (res.naics_level == "sector")]
    print("  Feb-2026 sector automation-share extremes:")
    o = latest.sort_values("auto_share")
    print("   lowest :", o.head(3)[["naics", "auto_share"]].to_dict("records"))
    print("   highest:", o.tail(3)[["naics", "auto_share"]].to_dict("records"))


if __name__ == "__main__":
    print("Phase 5 — AEI task-substitution (automation) industry index:")
    main()
    print("Done -> data/processed/exposure_aei_automation_industry.parquet")
