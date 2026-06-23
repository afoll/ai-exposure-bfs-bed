"""Phase 2 supplement: crosswalks + BTOS workbooks (AI supplement embedded).

Run after fetch_phase2.py. BLS-hosted SOC 2010<->2018 crosswalk is NOT here
(BLS blocks this host's IP — see DECISIONS.md); the Census occ list ships its
own crosswalk to SOC, and O*NET 30.0 + the Eloundou repo's
nem-onet-to-soc-crosswalk.xlsx cover SOC<->O*NET.
"""

from fetch_utils import fetch

# Census 2018 occupation code list WITH crosswalk (Census occ <-> SOC 2018) ---
fetch("https://www2.census.gov/programs-surveys/demo/guidance/industry-occupation/"
      "2018-occupation-code-list-and-crosswalk.xlsx",
      "crosswalks", "census_2018_occ_code_list_and_crosswalk.xlsx")

# Autor-Dorn occ1990dd consistent occupation codes (Webb maps to OCC1990) -----
DDORN = "https://www.ddorn.net/data/"
fetch(DDORN + "occ2010_occ1990dd.zip", "crosswalks", "ddorn_occ2010_occ1990dd.zip")
fetch(DDORN + "occ2005_occ1990dd.zip", "crosswalks", "ddorn_occ2005_occ1990dd.zip")
fetch(DDORN + "subfile_occ1990dd_occgroups.zip",
      "crosswalks", "ddorn_occ1990dd_occgroups.zip")

# Census BTOS — AI supplement is embedded in the standard response workbooks ---
# https://www.census.gov/hfp/btos/data_downloads  (SPA; real files at /downloads/)
BTOS = "https://www.census.gov/hfp/btos/downloads/"
fetch(BTOS + "Sector.xlsx", "btos_ai", "BTOS_Sector.xlsx")    # by NAICS sector — AI adoption by industry
fetch(BTOS + "National.xlsx", "btos_ai", "BTOS_National.xlsx")
fetch(BTOS + "State.xlsx", "btos_ai", "BTOS_State.xlsx")

print("\nSupplement done.")
