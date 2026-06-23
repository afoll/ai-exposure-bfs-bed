"""Phase 3 — Brynjolfsson-Mitchell-Rock SML (user-fetched 2026-05-18).

Faithful reconstruction of the occupation-level SML per the replication
ReadMe (openICPSR 114436) using O*NET 30.0 (current vintage; original used a
~2017 vintage — logged in DECISIONS):

 1. cf_report_DWAS_input.csv = q1–q21; cf_report_DWAS_physical_input.csv = q22–23.
 2. Keep `understand` >= 3.
 3. Drop main-file responses with zero variance across q1–q21 (quality check).
 4. Reverse q22,q23 -> 6 - value.
 5. qD = max(q15..q18) per response (data-intensity).
 6. Per-DWA score for each question (and qD) = MEDIAN across remaining responses.
 7. SML_dwa = mean of {q1–q14, q19–q23, qD}  (q15–18 enter only via qD).
 8. DWA -> Task via O*NET 'Tasks to DWAs' (mean of SML_dwa over a task's DWAs).
 9. Task -> Occupation: weight task SML by O*NET 'Task Ratings' Importance
    (Scale ID 'IM', Data Value / 5), grouped by O*NET-SOC -> SOC6.
10. Standardize (z), OEWS-2025 employment-weight to NAICS sector + NAICS-3,
    append to exposure_industry_long, refresh the correlation matrix.
"""

from __future__ import annotations

import pathlib

import matplotlib.pyplot as plt
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROC = ROOT / "data" / "processed"
FIGS = ROOT / "paper" / "figures"
SML = RAW / "sml_brynjolfsson"
ONET = RAW / "onet" / "db_30_0_text"

Q_MAIN = [f"q{i}" for i in range(1, 22)]          # q1..q21
AVG_Q = [f"q{i}" for i in range(1, 15)] + [f"q{i}" for i in range(19, 24)]
# -> q1..q14, q19..q23  (+ qD), per the ReadMe


def _z(s: pd.Series) -> pd.Series:
    return (s - s.mean()) / s.std(ddof=0)


def per_dwa_scores() -> pd.DataFrame:
    main = pd.read_csv(SML / "cf_report_DWAS_input.csv")
    phys = pd.read_csv(SML / "cf_report_DWAS_physical_input.csv")
    main = main[pd.to_numeric(main.understand, errors="coerce") >= 3].copy()
    phys = phys[pd.to_numeric(phys.understand, errors="coerce") >= 3].copy()

    qm = main[Q_MAIN].apply(pd.to_numeric, errors="coerce")
    main = main[qm.var(axis=1, skipna=True) > 0]            # drop 0-variance rows
    qm = qm.loc[main.index]
    main["qD"] = qm[["q15", "q16", "q17", "q18"]].max(axis=1)

    for q in ["q22", "q23"]:
        phys[q] = 6 - pd.to_numeric(phys[q], errors="coerce")  # reverse

    # per-DWA medians
    mcols = [f"q{i}" for i in range(1, 15)] + [f"q{i}" for i in range(19, 22)] + ["qD"]
    for c in mcols:
        main[c] = pd.to_numeric(main[c], errors="coerce")
    dwa_main = main.groupby("dwa_id")[mcols].median()
    dwa_phys = phys.groupby("dwa_id")[["q22", "q23"]].median()
    dwa = dwa_main.join(dwa_phys, how="left")
    dwa["sml_dwa"] = dwa[[c for c in AVG_Q if c in dwa] + ["qD"]].mean(axis=1)
    return dwa.reset_index()[["dwa_id", "sml_dwa"]]


def dwa_to_occupation(dwa: pd.DataFrame) -> pd.DataFrame:
    t2d = pd.read_csv(ONET / "Tasks to DWAs.txt", sep="\t")
    t2d = t2d.rename(columns={"DWA ID": "dwa_id", "Task ID": "task_id",
                              "O*NET-SOC Code": "onet_soc"})
    tj = t2d.merge(dwa, on="dwa_id", how="inner")
    task_sml = tj.groupby(["onet_soc", "task_id"]).sml_dwa.mean().reset_index()

    tr = pd.read_csv(ONET / "Task Ratings.txt", sep="\t")
    im = tr[tr["Scale ID"] == "IM"].rename(
        columns={"O*NET-SOC Code": "onet_soc", "Task ID": "task_id",
                 "Data Value": "im"})[["onet_soc", "task_id", "im"]]
    m = task_sml.merge(im, on=["onet_soc", "task_id"], how="inner")
    m["w"] = m.im / 5.0
    occ = (m.groupby("onet_soc")
             .apply(lambda d: (d.sml_dwa * d.w).sum() / d.w.sum(),
                    include_groups=False)
             .rename("sml").reset_index())
    occ["soc"] = occ.onet_soc.str.split(".").str[0]
    return occ.groupby("soc", as_index=False).sml.mean()


def main() -> None:
    dwa = per_dwa_scores()
    occ = dwa_to_occupation(dwa)
    occ["sml_z"] = _z(occ.sml)
    occ.to_parquet(PROC / "exposure_sml_soc.parquet", index=False)
    lo = occ.nsmallest(4, "sml").soc.tolist()
    hi = occ.nlargest(4, "sml").soc.tolist()
    print(f"  exposure_sml_soc: {occ.shape} SOC | low SML {lo} | high SML {hi}")

    # OEWS-2025 employment-weighted roll-up (same recipe as AIOE/Eloundou)
    oews = pd.read_parquet(PROC / "oews_emp_industry_occ.parquet")
    oews = oews[oews.vintage == "2025"]
    ind = pd.read_parquet(PROC / "exposure_industry_long.parquet")
    ind = ind[ind.measure != "SML"]  # idempotent re-run

    rows = []
    for level in ["sector", "naics3"]:
        emp = oews[oews.naics_level == level][["naics", "soc", "emp"]]
        m = emp.merge(occ[["soc", "sml"]], on="soc", how="inner")
        g = (m.groupby("naics")
               .apply(lambda d: (d.emp * d.sml).sum() / d.emp.sum(),
                      include_groups=False)
               .rename("exposure").reset_index())
        if level == "naics3":
            g["naics"] = g.naics.str[:3]
        g["measure"] = "SML"
        g["naics_level"] = level
        rows.append(g)
    sml_ind = pd.concat(rows, ignore_index=True)
    sml_ind["exposure_z"] = sml_ind.groupby(
        ["measure", "naics_level"]).exposure.transform(_z)
    ind = pd.concat([ind, sml_ind], ignore_index=True)
    ind.to_parquet(PROC / "exposure_industry_long.parquet", index=False)

    for level in ["sector", "naics3"]:
        wide = (ind[ind.naics_level == level]
                .pivot_table(index="naics", columns="measure",
                             values="exposure_z"))
        pear = wide.corr().round(3)
        pear.to_csv(PROC / f"exposure_correlation_{level}.csv")
        print(f"\n  Pearson correlation ({level}, n={wide.dropna().shape[0]}):")
        print(pear.to_string())

    wide = (ind[ind.naics_level == "naics3"]
            .pivot_table(index="naics", columns="measure", values="exposure_z"))
    pear = wide.corr().round(3)
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    im = ax.imshow(pear.values, vmin=-1, vmax=1, cmap="RdBu_r")
    ax.set_xticks(range(len(pear)))
    ax.set_xticklabels(pear.columns, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(len(pear)))
    ax.set_yticklabels(pear.index, fontsize=8)
    for i in range(len(pear)):
        for j in range(len(pear)):
            v = pear.values[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8,
                    color="white" if abs(v) > .6 else "black")
    ax.set_title("Ex-ante AI exposure: cross-measure correlation\n"
                 "(NAICS-3, OEWS-2025 weighted)", fontsize=10)
    fig.colorbar(im, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(FIGS / "exposure_correlation_naics3.png", dpi=200)
    print("  figure -> paper/figures/exposure_correlation_naics3.png")

    # refresh Phase-4 panel with SML sector exposure
    from build_industry_exposure import OEWS_SECTOR_TO_BFS
    sec = ind[ind.naics_level == "sector"].copy()
    sec["bfs_sector"] = sec.naics.map(OEWS_SECTOR_TO_BFS)
    sec = sec.dropna(subset=["bfs_sector"])
    piv = sec.pivot_table(index="bfs_sector", columns="measure",
                          values="exposure_z")
    piv.columns = [f"expo_z_{c}" for c in piv.columns]
    bfs = pd.read_parquet(PROC / "bfs_national_naics_month.parquet")
    bfs.merge(piv, left_on="naics_sector", right_index=True, how="left"
              ).to_parquet(PROC / "bfs_national_with_exposure.parquet",
                           index=False)
    print("  bfs_national_with_exposure refreshed (+SML)")


if __name__ == "__main__":
    print("Building SML (faithful ReadMe reconstruction, O*NET 30.0):")
    main()
    print("\nDone -> data/processed/")
