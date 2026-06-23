"""Phase 5+ — parse BLS BED flat-files into the industry × quarter dynamism panel.

Source: data/raw/bed/ (user-fetched 2026-05-19 from BLS flat-file directory
https://download.bls.gov/pub/time.series/bd/).

BLS BED ('BD' program) is QCEW-derived quarterly establishment dynamics. We
filter to:
  ownership   = 5 (Private sector)
  periodicity = Q (Quarterly)
  ratelevel   = L (Level — raw counts, not the within-quarter rate)
  state       = 00 (US national; Path A)
  sizeclass   = 00 (industry, not size-class detail)
  dataclass   ∈ {01 Gross Job Gains, 04 Gross Job Losses,
                 07 Establishment Births, 08 Establishment Deaths}
  dataelement: 1 (Employment) for gains/losses, 2 (Number of Establishments)
               for births/deaths
  seasonal    ∈ {S, U}; we keep both, U is the primary (matches BFS convention)

Industry: BED uses BLS supersector codes (1xxxxx, 2xxxxx) plus 3-digit NAICS
encoded as 300+naics3 (e.g. 300721 = NAICS 721). NAICS-3 is directly
comparable to our naics3 exposure measures; supersector requires collapsing
NAICS 2-digit pairs (Nat-Res 11+21, Financial 52+53, Prof-Bus 54+55+56,
Ed-Health 61+62, Leisure 71+72) — kept as a robustness slice.

Output: data/processed/bed_industry_quarterly.parquet (long).
"""

from __future__ import annotations

import pathlib
import sys

import pandas as pd

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = pathlib.Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "bed"
PROC = ROOT / "data" / "processed"

KEEP_DATACLASS = {
    "01": "gross_job_gains",   # employment (dataelement 1)
    "04": "gross_job_losses",  # employment (dataelement 1)
    "07": "estab_births",      # establishment count (dataelement 2)
    "08": "estab_deaths",      # establishment count (dataelement 2)
}
EXPECT_DE = {"01": "1", "04": "1", "07": "2", "08": "2"}


def _strip_str(df: pd.DataFrame, cols) -> pd.DataFrame:
    for c in cols:
        df[c] = df[c].astype(str).str.strip()
    return df


def load_series() -> pd.DataFrame:
    s = pd.read_csv(RAW / "bd.series", sep="\t", dtype=str)
    s.columns = [c.strip() for c in s.columns]
    s = _strip_str(s, s.columns)
    keep = ((s.ownership_code == "5") & (s.periodicity_code == "Q")
            & (s.ratelevel_code == "L") & (s.state_code == "00")
            & (s.sizeclass_code == "00")
            & (s.dataclass_code.isin(KEEP_DATACLASS))
            & (s.seasonal.isin(["S", "U"])))
    s = s[keep].copy()
    # enforce dataelement matching dataclass (gains/losses=emp; births/deaths=estabs)
    s = s[s.apply(lambda r: r.dataelement_code == EXPECT_DE[r.dataclass_code],
                  axis=1)]
    return s


def load_industry() -> pd.DataFrame:
    i = pd.read_csv(RAW / "bd.industry", sep="\t", dtype=str)
    i.columns = [c.strip() for c in i.columns]
    i = _strip_str(i, ["industry_code", "industry_name"])
    i["naics_level"] = i.industry_code.map(_industry_level)
    i["naics3"] = i.industry_code.where(
        i.naics_level == "naics3").str[3:].astype("string")
    return i[["industry_code", "industry_name", "naics_level", "naics3"]]


def _industry_level(code: str) -> str:
    if code == "000000":
        return "total_private"
    if code in {"100000", "200000"}:
        return "supersector_group"      # Goods-producing / Service-providing
    if code.startswith("100") or code.startswith("200"):
        return "supersector"            # 13 leaf supersectors (display 2)
    if code.startswith("300"):
        return "naics3"
    return "other"


def load_data() -> pd.DataFrame:
    # 196 MB, ~3.5M rows; tab-separated; pad/strip series_id
    d = pd.read_csv(RAW / "bd.data.0.Current", sep="\t", dtype=str,
                    engine="c", na_filter=False)
    d.columns = [c.strip() for c in d.columns]
    d["series_id"] = d.series_id.str.strip()
    d["value"] = pd.to_numeric(d.value, errors="coerce")
    d = d.dropna(subset=["value"])
    # quarter -> month start  Q01=Jan, Q02=Apr, Q03=Jul, Q04=Oct
    qm = {"Q01": 1, "Q02": 4, "Q03": 7, "Q04": 10}
    d = d[d.period.isin(qm)]
    d["date"] = pd.to_datetime(dict(year=d.year.astype(int),
                                    month=d.period.map(qm), day=1))
    return d[["series_id", "year", "period", "date", "value"]]


def main() -> None:
    s = load_series()
    print(f"  bd.series filtered: {len(s):,} series "
          f"({s.seasonal.value_counts().to_dict()})")
    ind = load_industry()
    s = s.merge(ind, on="industry_code", how="left")
    print(f"  industries: {s.naics_level.value_counts().to_dict()}")

    d = load_data()
    print(f"  bd.data.0.Current loaded: {len(d):,} rows "
          f"({d.date.min():%Y-%m}..{d.date.max():%Y-%m})")

    j = d.merge(
        s[["series_id", "industry_code", "industry_name", "naics_level",
           "naics3", "seasonal", "dataclass_code"]],
        on="series_id", how="inner")
    j["measure"] = j.dataclass_code.map(KEEP_DATACLASS)
    out = j[["date", "year", "period", "industry_code", "industry_name",
             "naics_level", "naics3", "seasonal", "measure", "value"]].copy()
    out.to_parquet(PROC / "bed_industry_quarterly.parquet", index=False)
    print(f"\n  bed_industry_quarterly: {out.shape}")
    print(out.groupby(["naics_level", "seasonal", "measure"]).size()
              .unstack(fill_value=0).to_string())

    # sanity: 2024 total-private US, unadjusted; expect quarterly numbers
    chk = (out[(out.industry_code == "000000") & (out.seasonal == "U")
               & (out.date.dt.year == 2024)]
           .pivot_table(index="period", columns="measure", values="value"))
    print("\n  Total private 2024 (U; gains/losses in thousands of jobs; "
          "births/deaths in thousands of establishments):")
    print(chk.round(0).to_string())


if __name__ == "__main__":
    print("Phase 5+ — parsing BLS BED flat-files:")
    main()
    print("\nDone -> data/processed/bed_industry_quarterly.parquet")
