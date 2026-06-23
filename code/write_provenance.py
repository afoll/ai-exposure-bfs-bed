"""Generate per-source data/raw/<src>/README.md provenance files.

Idempotent: rewrites the README from the spec below + a live file listing.
Provenance facts (URL, retrieval date, version) are authored here so the
record is reproducible rather than hand-maintained.
"""

import pathlib

RAW = pathlib.Path(__file__).resolve().parents[1] / "data" / "raw"
DATE = "2026-05-17"

SPEC = {
    "bfs": (
        "Census Business Formation Statistics",
        "https://www.census.gov/econ/bfs/data.html (csv tree)",
        "Current vintage; entire series restated to 2022 NAICS in the 2025 "
        "Annual Update. Monthly file covers US + 56 geos, 21 NAICS sectors, "
        "2004–2026, series BA_BA/BA_HBA/BA_WBA/BA_CBA + BF_* incl. projected "
        "PBF4Q/PBF8Q. Weekly NAICS-2/3 = Special Projects.",
    ),
    "bds": (
        "Census Business Dynamics Statistics",
        "https://www2.census.gov/programs-surveys/bds/tables/time-series/2022/",
        "2022 release (latest; annual, lags). economywide/sector/state/"
        "state×sector. Firm + estab births by NAICS.",
    ),
    "aei": (
        "Anthropic Economic Index",
        "https://huggingface.co/datasets/Anthropic/EconomicIndex",
        "All 5 releases (2025-02-10, 2025-03-27, 2025-09-15, 2026-01-15, "
        "2026-03-24) + labor_market_impacts. Task- and geography-level.",
    ),
    "aioe": (
        "Felten–Raj–Seamans AI Occupational Exposure",
        "https://github.com/AIOE-Data/AIOE",
        "git clone @ adca5fc2cd0e9a659ff05278b7fa7a53f4f324c1 (.git removed). "
        "AIOE_DataAppendix.xlsx: SOC AIOE / NAICS AIIE / county AIGE; "
        "+ generative-AI (language, image) AIOE/AIIE.",
    ),
    "eloundou_gpt": (
        "Eloundou et al. GPT/LLM exposure",
        "https://github.com/openai/GPTs-are-GPTs",
        "git clone @ 0471612fef3cc22b74fb884d27bff9dbd3770582 (.git removed). "
        "data/occ_level.csv = O*NET-SOC E1/E2 alpha/beta/gamma (GPT-4 + human); "
        "includes nem-onet-to-soc-crosswalk.xlsx.",
    ),
    "onet": (
        "O*NET database 30.0",
        "https://www.onetcenter.org/dl_files/database/db_30_0_text.zip",
        "Current vintage at retrieval. Abilities + Task ratings for "
        "occupation→industry weighting and exposure-rubric inputs.",
    ),
    "crosswalks": (
        "Occupation/industry crosswalks",
        "census.gov/naics/concordances ; census.gov demo guidance ; ddorn.net",
        "NAICS 2017↔2022 (Census); Census-2018-occ↔SOC2018 (Census, ships own "
        "crosswalk); occ1990dd occ2010/occ2005 + occgroups (Autor–Dorn). "
        "MISSING: BLS SOC-2010↔2018 (BLS IP-blocked) — likely non-binding; "
        "vintage selection deferred to Phase-3 user check-in.",
    ),
    "btos_ai": (
        "Census Business Trends & Outlook Survey — AI supplement",
        "https://www.census.gov/hfp/btos/data_downloads",
        "AI supplement is embedded in the standard response workbooks "
        "(Sector/National/State .xlsx; sheet 'Response Estimates' + Data "
        "Dictionary). By 2017 NAICS sector, state, top-25 MSA.",
    ),
    "webb": (
        "Webb (2020) AI/software/robot exposure",
        "https://www.michaelwebb.co/ (Data link, via mailing-list form)",
        "USER-FETCHED 2026-05-18. exposure_by_occ1990dd_lswt2010.xls is CSV "
        "content despite the .xls name (verified). occ1990dd + lswt2010 (ACS "
        "2010 FTE wt) + pct_ai/pct_software/pct_robot percentiles. occ1990dd"
        "->SOC roll-up to NAICS is an OPEN crosswalk-vintage user check-in.",
    ),
    "sml_brynjolfsson": (
        "Brynjolfsson-Mitchell-Rock Suitability for Machine Learning",
        "https://doi.org/10.3886/E114436V1 (openICPSR 114436)",
        "USER-FETCHED 2026-05-18 (114436-V1.zip, unzipped). Raw CrowdFlower "
        "rubric responses (q1-23 per DWA) + processor + ReadMe. SOC-level SML "
        "is RECONSTRUCTED faithfully per the ReadMe using O*NET 30.0 "
        "(code/build_sml_exposure.py) -> exposure_sml_soc.parquet.",
    ),
    "bed": (
        "BLS BED — Business Employment Dynamics (flat-file directory)",
        "https://download.bls.gov/pub/time.series/bd/",
        "USER-FETCHED 2026-05-19 (BLS IP-blocks this host). Full directory "
        "minus bd.data.1.AllItems (stale revisions) and bd.contacts/bd.county "
        "(placeholders). bd.data.0.Current (~196 MB) + bd.series + 12 mapping "
        "files + bd.txt codebook. Parsed by code/build_bed_panel.py -> "
        "data/processed/bed_industry_quarterly.parquet.",
    ),
    "oews": (
        "BLS OEWS industry x occupation employment matrices",
        "https://www.bls.gov/oes/tables.htm (national industry-specific)",
        "USER-FETCHED 2026-05-18 (BLS IP-blocks this host). oesm25in4.zip "
        "(M2025, latest) + oesm18in4.zip (M2018, brief robustness vintage); "
        "unzipped alongside. nat3d/natsector used for the occ->industry "
        "employment-weighted roll-up (code/build_oews_weights.py).",
    ),
}


def main() -> None:
    for src, (title, url, note) in SPEC.items():
        d = RAW / src
        d.mkdir(parents=True, exist_ok=True)
        files = sorted(
            f"- `{p.relative_to(d).as_posix()}` ({p.stat().st_size:,} B)"
            for p in d.rglob("*")
            if p.is_file() and p.name != "README.md"
        )
        listing = "\n".join(files) if files else "_(no files — blocked)_"
        (d / "README.md").write_text(
            f"# {title}\n\n"
            f"- **Source URL:** {url}\n"
            f"- **Retrieved:** {DATE}\n"
            f"- **Notes / version:** {note}\n\n"
            f"## Files\n{listing}\n",
            encoding="utf-8",
        )
        print(f"  wrote {src}/README.md ({len(files)} files)")


if __name__ == "__main__":
    main()
