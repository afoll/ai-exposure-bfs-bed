# AI Exposure Measures Are Not Interchangeable

**Replication archive for:** Andrew Follett, *"AI Exposure Measures Are Not
Interchangeable: Evidence from U.S. Business Dynamics, 2018–2026."*

This repository holds the construction code, the derived ("processed") data, the
figures and tables, and the full provenance documentation for the working paper.
The compiled paper is at [`paper/draft.pdf`](paper/draft.pdf).

---

## What the paper does

I show that the most-used indices of AI exposure do not agree on what exposure
means, and that they can detect different channels of disruption in applied
settings. A capability-based family (Felten AIOE/AIIE, Eloundou GPT) is
near-collinear at the industry level; a machine-learning-suitability measure
(Brynjolfsson–Mitchell–Rock SML) is only partially related to it; and a
patent-overlap measure (Webb 2020) is essentially orthogonal to all three. I
test the measures against realized Claude use (Anthropic Economic Index) and two
U.S. business-dynamics datasets — Census Business Formation Statistics (BFS)
new-business applications, and BLS Business Employment Dynamics (BED) gross job
flows. New-business formation does not yet respond differentially to any ex-ante
exposure index at the industry level. Capability-based AI exposure *is*
associated with elevated industry-level gross job losses post-o3 — and realized
Claude automation runs in the *opposite* direction from ex-ante capability on
the same NAICS-3 panel, so potential and realized AI use do not map to business
dynamics the same way.

### Suggested citation

> Follett, Andrew (2026). "AI Exposure Measures Are Not Interchangeable:
> Evidence from U.S. Business Dynamics, 2018–2026." Working paper.
> https://github.com/afoll/ai-exposure-bfs-bed

---

## Repository layout

```
code/            Python pipeline: fetch -> build panels/exposure -> analysis -> figures
data/
  processed/     Derived panels and exposure matrices (parquet/CSV) — the model inputs
  raw/           Provenance READMEs only (the bulk raw inputs are NOT redistributed; see below)
paper/
  draft.tex      LaTeX source (self-contained bibliography); draft.pdf is the compiled paper
  appendix_*.tex Robustness and exposure-construction appendices
  tables/        Model-output tables (CSV) produced by the phase scripts
  figures/       Publication figures (PNG)
data-viz/        Plotly generators for the interactive supplement
docs/            Rendered interactive supplement (GitHub Pages entry point: docs/index.html)
notes/           Methodology.md (method of record) and Exposure_Measures_Provenance.md
requirements.txt Python dependencies
```

---

## Reproduction guide

The project targets **Python 3.14** on Windows but is platform-agnostic (CPU is
the supported path; no accelerator is required). It uses a repo-local virtual
environment and `pip`.

```bash
python -m venv .venv
# Windows:  .venv\Scripts\python -m pip install -r requirements.txt
# POSIX:    .venv/bin/python   -m pip install -r requirements.txt
```

### 1. Fetch the raw inputs

The raw data (~850 MB across 12 sources) is **not** shipped in this archive.
Every source is documented in `data/raw/README.md` and a per-source
`data/raw/<source>/README.md` (origin URL, retrieval date, version). The
public sources are fetched by:

```bash
.venv/Scripts/python code/fetch_phase2.py
.venv/Scripts/python code/fetch_phase2_crosswalks_btos.py
```

A few sources must be downloaded by hand (BLS OEWS/BED were IP-blocking
automated requests at retrieval time; Webb and SML are manual deposits) — the
relevant `data/raw/<source>/README.md` gives the exact file and URL.

### 2. Build the panels and exposure stack

```bash
.venv/Scripts/python code/build_panels.py            # BFS national/state/weekly panels
.venv/Scripts/python code/build_bed_panel.py         # BED job-flow + births/deaths panel
.venv/Scripts/python code/run_exposure_pipeline.py   # exposure stack, in the one correct order
```

`run_exposure_pipeline.py` is the orchestrator: it rebuilds the five ex-ante
measures plus the AEI realized-use comparator in dependency order and asserts
that the stored AIIE is the 2017→2022-reconciled series (the order matters —
`reconcile_aiie_naics.py` must run *after* `build_industry_exposure.py`). Run it
rather than the individual builders.

### 3. Run the analysis

These consume only `data/processed/` and write into `paper/tables/` and
`paper/figures/`:

```bash
.venv/Scripts/python code/phase4b_naics3.py            # entry-margin null (NAICS-3, WCB)
.venv/Scripts/python code/phase4c_outcome_robustness.py
.venv/Scripts/python code/phase5_substitution.py
.venv/Scripts/python code/phase6_dynamism.py
.venv/Scripts/python code/phase6b_bed_panel_twfe.py    # central BED panel TWFE result
.venv/Scripts/python code/phase7_placebo_breaks.py     # break-date robustness
.venv/Scripts/python code/phase7_event_study_bed.py
.venv/Scripts/python code/phase7_mde_composition.py
.venv/Scripts/python code/phase8_automation_naics3.py # realized automation vs capability, NAICS-3 BED job flows (F6)
.venv/Scripts/python code/build_paper_figures.py       # paper figures F5/F7
```

`code/sanity_checks.py` runs cross-cutting data checks. The earlier
`phase4_*.py` scripts are the sector-level exploratory pass that
`phase4b`/`phase4c` supersede; they are retained for completeness.

---

## Data availability statement

**Included:** all *derived* data products in `data/processed/` (~2 MB of
parquet/CSV) — the harmonized panels and the five-measure exposure matrix that
the models consume. These are transformations of public data and are released
under CC-BY-4.0 (see `LICENSE-data`), subject to the upstream providers' terms.

**Not included (regenerable):** the raw upstream inputs, which are large and in
several cases carry their own redistribution terms. They are fully documented
for re-download in `data/raw/`:

| Source | Provider | Notes |
|---|---|---|
| BFS, BDS, BTOS | U.S. Census Bureau | Public domain; fetched by `fetch_phase2*.py` |
| BED, OEWS | U.S. Bureau of Labor Statistics | Public domain; manual download (IP-blocking at retrieval) |
| Economic Index | Anthropic | Hugging Face dataset; honor its terms |
| AIOE | Felten, Raj & Seamans | GitHub release |
| GPT exposure | Eloundou et al. | GitHub release |
| SML | Brynjolfsson, Mitchell & Rock | openICPSR 114436; raw rubric, SML reconstructed |
| Webb (2020) | Michael Webb | michaelwebb.co |
| O*NET 30.0 | NCS O*NET Development | onetcenter.org |

A central data constraint: public monthly BFS has **no state×industry** cell, so
the workhorse panel is US × NAICS-sector × month. The state and BDS strands are
robustness only; no imputation is used. See `notes/Methodology.md` for the full
method of record.

---

## License

- **Code** (`code/`, `data-viz/`): MIT — see [`LICENSE`](LICENSE).
- **Data, figures, tables, docs, and prose**: CC-BY-4.0 — see
  [`LICENSE-data`](LICENSE-data), and note the third-party upstream terms.

## Note on assistive AI

Large language models were used as coding and data-assembly assistants in
constructing the replication pipeline (crosswalks, panel construction,
regression and bootstrap implementations, figure code). The author selected the
research design, verified outputs, made all interpretation decisions, and wrote
the paper. This archive documents all generated code and intermediate data
products.

© 2026 Andrew Follett.
