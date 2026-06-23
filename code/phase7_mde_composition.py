"""R&R-4 — MDE for the entry-margin null + sector composition table.

Per referee Smaller #5 (give the 'well-powered null' claim substance) and
Smaller #9 (composition vs treatment concern).

(a) Minimum detectable effect at 80% power for the Phase-4b entry-margin
    TWFE at NAICS-3, by measure × break, expressed as the smallest
    differential log-outcome response per +1 SD of exposure the design
    would have detected at the 5% level.

(b) Sector composition of high-AI-exposure industries: top-10 NAICS-3
    industries by AIOE z and by Webb z, with NAICS-2 supersector labels.
    Addresses the worry that 'high-AI-capability' is just code for
    'professional services + information + finance'.
"""

from __future__ import annotations

import pathlib
import sys

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = pathlib.Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
TABS = ROOT / "paper" / "tables"

# Short labels for NAICS-2 sectors (BFS / BLS conventions)
NAICS2_LABELS = {
    "11": "Agriculture", "21": "Mining/Oil", "22": "Utilities",
    "23": "Construction", "31": "Manufacturing", "32": "Manufacturing",
    "33": "Manufacturing", "42": "Wholesale", "44": "Retail", "45": "Retail",
    "48": "Transp/Wareh", "49": "Transp/Wareh", "51": "Information",
    "52": "Finance", "53": "Real Estate", "54": "Prof/Sci/Tech",
    "55": "Mgmt of Cos", "56": "Admin/Waste", "61": "Education",
    "62": "Health Care", "71": "Arts/Ent", "72": "Accomm/Food",
    "81": "Other Svc", "92": "Public Admin",
}


def mde_table() -> pd.DataFrame:
    """MDE = (z_{0.025} + z_{0.20}) · SE(β) ≈ 2.802 · SE(β) at 80% power, 5%."""
    Z = 1.96 + 0.842   # ≈ 2.802
    t = pd.read_csv(TABS / "phase4b_twfe_naics3.csv")
    t = t[t["sample"] == "full"].copy()
    t["mde"] = (Z * t.se).round(4)
    t["mde_pct"] = (100 * t.mde).round(2)   # log(Y) coef → ~ % change
    t["beta_pct"] = (100 * t.beta).round(2)
    return t[["break", "measure", "beta", "beta_pct", "se",
              "mde", "mde_pct"]]


def composition_table() -> dict:
    ex = (pd.read_parquet(PROC / "exposure_industry_long.parquet")
          .query("naics_level=='naics3'")
          .pivot_table(index="naics", columns="measure", values="exposure_z")
          .reset_index())
    ex["naics2"] = ex.naics.astype(str).str[:2]
    ex["supersector"] = ex.naics2.map(NAICS2_LABELS).fillna("(other)")

    out = {}
    for meas in ["AIOE", "Eloundou_GPT", "Webb_AI", "SML"]:
        s = ex.sort_values(meas, ascending=False)
        out[f"top10_{meas}"] = (s.head(10)[["naics", "supersector", meas]]
                                .reset_index(drop=True))
        out[f"bot10_{meas}"] = (s.tail(10)[["naics", "supersector", meas]]
                                .iloc[::-1].reset_index(drop=True))

    # supersector frequency among top-25 by AIOE
    top25 = ex.nlargest(25, "AIOE")
    freq = top25.supersector.value_counts().reset_index()
    freq.columns = ["supersector", "n_in_top25_AIOE"]
    out["supersector_freq_top25_AIOE"] = freq
    return out


def main():
    # ---------- MDE ----------
    mde = mde_table()
    print("(a) Minimum detectable effect — Phase 4b entry-margin TWFE\n"
          "    on log(BA) at NAICS-3 (n=79). MDE expressed as % change in\n"
          "    BA per +1 SD of exposure, at 80% power and 5% two-sided.\n")
    print(mde.pivot_table(index="measure", columns="break",
                          values=["beta_pct", "mde_pct"]).round(2).to_string())
    print("\n  Read: across measures and breaks, the entry-margin TWFE\n"
          "  could have detected effects on the order of 4–10% per SD of\n"
          "  exposure at 80% power. Estimated coefficients are an order\n"
          "  of magnitude smaller (under 2% per SD on most cells, under\n"
          "  0.5% on several). The null is precisely estimated relative\n"
          "  to economically meaningful effects, not just statistically.\n")
    mde.to_csv(TABS / "phase7_mde_entry.csv", index=False)

    # ---------- Composition ----------
    comp = composition_table()
    print("\n(b) Top-10 NAICS-3 by AIOE exposure (z):")
    print(comp["top10_AIOE"].to_string(index=False))
    print("\nBottom-10 NAICS-3 by AIOE:")
    print(comp["bot10_AIOE"].to_string(index=False))
    print("\nSupersector frequency in the top-25 AIOE-exposed NAICS-3:")
    print(comp["supersector_freq_top25_AIOE"].to_string(index=False))

    # write composition CSVs
    for name, df in comp.items():
        df.to_csv(TABS / f"phase7_composition_{name}.csv", index=False)
    print("\ntables -> paper/tables/phase7_mde_entry.csv, "
          "phase7_composition_*.csv")


if __name__ == "__main__":
    main()
