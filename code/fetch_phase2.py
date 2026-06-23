"""Phase 2 raw-data collection — public, ungated sources.

Run: .venv/Scripts/python.exe code/fetch_phase2.py
Gated sources handled separately (see DECISIONS.md): Webb (mailing-list form),
Brynjolfsson SML (openICPSR login), BLS OEWS (BLS blocks this host's IP).
GitHub repos (AIOE, GPTs-are-GPTs) are git-cloned, not fetched here.

Every source URL is recorded here in-code with the retrieval mechanism; the
per-source data/raw/<src>/README.md carries URL + retrieval date + version.
"""

from fetch_utils import fetch

# --- Census Business Formation Statistics (current vintage, 2022 NAICS) -------
# https://www.census.gov/econ/bfs/data.html  (data.html → csv/ tree)
BFS = "https://www.census.gov/econ/bfs/csv/"
fetch(BFS + "bfs_monthly.csv", "bfs", "bfs_monthly.csv")          # monthly, US + all states, by NAICS sector, BA/HBA/WBA/BF
fetch(BFS + "bfs_quarterly.csv", "bfs", "bfs_quarterly.csv")      # historic quarterly 2004Q3–2020Q4
fetch(BFS + "naics2.csv", "bfs", "bfs_weekly_naics2.csv")         # special projects: weekly by NAICS-2 sector
fetch(BFS + "naics3.csv", "bfs", "bfs_weekly_naics3.csv")         # special projects: weekly by NAICS-3 sub-sector
fetch(BFS + "2022_2017_BFS_weights.csv", "bfs", "bfs_2022_to_2017_naics_weights.csv")

# --- Census Business Dynamics Statistics (2022 release) -----------------------
BDS = "https://www2.census.gov/programs-surveys/bds/tables/time-series/2022/"
fetch(BDS + "bds2022.csv", "bds", "bds2022_economywide.csv")
fetch(BDS + "bds2022_sec.csv", "bds", "bds2022_sector.csv")       # by NAICS sector (firm births by industry)
fetch(BDS + "bds2022_st.csv", "bds", "bds2022_state.csv")
fetch(BDS + "bds2022_st_sec.csv", "bds", "bds2022_state_sector.csv")

# --- O*NET 30.0 (current vintage) — abilities, tasks -------------------------
fetch("https://www.onetcenter.org/dl_files/database/db_30_0_text.zip",
      "onet", "db_30_0_text.zip")

# --- NAICS 2017 ↔ 2022 concordance (Census) ----------------------------------
fetch("https://www.census.gov/naics/concordances/2017_to_2022_NAICS.xlsx",
      "crosswalks", "census_2017_to_2022_NAICS.xlsx")

# --- Census BTOS Artificial Intelligence supplement --------------------------
# https://www.census.gov/hfp/btos/data_downloads
fetch("https://www.census.gov/hfp/btos/downloads/AISupplement.xlsx",
      "btos_ai", "BTOS_AISupplement.xlsx")
fetch("https://www.census.gov/hfp/btos/downloads/BTOS%20Cumulative%20PUF.xlsx",
      "btos_ai", "BTOS_Cumulative_PUF.xlsx")

print("\nDone. Gated sources (Webb, SML, OEWS) pending — see DECISIONS.md.")
