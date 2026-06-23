# data/raw/ — provenance master

All retrieved 2026-05-17 (Phase 2). Pristine downloads — never overwrite;
`code/fetch_utils.py` versions any revised series as `*__revYYYYMMDD`. Each
subdir has its own README; this is the index. Fetch scripts:
`code/fetch_phase2.py`, `code/fetch_phase2_crosswalks_btos.py`.

| Source | Dir | Status | Origin |
|---|---|---|---|
| Census BFS (monthly US+states, quarterly, weekly NAICS-2/3, NAICS weights) | `bfs/` | ✅ complete | census.gov/econ/bfs/csv |
| Census BDS (economywide, sector, state, state×sector; 2022 release) | `bds/` | ✅ complete | www2.census.gov/programs-surveys/bds |
| Anthropic Economic Index (5 releases + labor_market_impacts) | `aei/` | ✅ complete | HF `Anthropic/EconomicIndex` |
| Felten AIOE (SOC/NAICS/county appendices, gen-AI) | `aioe/` | ✅ complete | github.com/AIOE-Data/AIOE @ adca5fc |
| Eloundou GPT exposure (occ_level, labelset, O*NET) | `eloundou_gpt/` | ✅ complete | github.com/openai/GPTs-are-GPTs @ 0471612 |
| O*NET 30.0 database (abilities, tasks) | `onet/` | ✅ complete | onetcenter.org |
| Crosswalks (NAICS 2017↔2022; Census-occ↔SOC2018; occ1990dd) | `crosswalks/` | ⚠️ partial | census.gov, ddorn.net |
| Census BTOS (AI supplement embedded; sector/national/state) | `btos_ai/` | ✅ complete | census.gov/hfp/btos |
| Webb 2020 exposure (AI/software/robot, occ1990dd) | `webb/` | ✅ user-fetched 2026-05-18 | michaelwebb.co |
| BLS OEWS industry×occupation matrices (M2025 + M2018) | `oews/` | ✅ user-fetched 2026-05-18 | bls.gov/oes |
| Brynjolfsson SML (raw rubric; SOC reconstructed) | `sml_brynjolfsson/` | ✅ user-fetched 2026-05-18 | openICPSR 114436 |
| BLS BED — establishment births/deaths + job flows quarterly | `bed/` | ✅ user-fetched 2026-05-19 | download.bls.gov/pub/time.series/bd/ |

**All data sources resolved.** Phase-6 creative-destruction test now possible
via BED (`build_bed_panel.py` → `bed_industry_quarterly.parquet`; estab
births/deaths at supersector only, job-flow components at NAICS-3). **Crosswalk gap:** BLS SOC-2010↔2018 crosswalk is BLS-hosted (blocked);
Census occ list ships its own SOC2018 map and O*NET/Eloundou cover SOC↔O*NET, so
this is likely non-binding — confirm at Phase 3 crosswalk check-in.
