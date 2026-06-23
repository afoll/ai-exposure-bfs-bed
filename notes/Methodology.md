# Methodology — method of record

_Concise, current as of 2026-05-18 (Phase 3 complete). Authoritative for how
the empirics are built; supersedes the brief where data reality forced a change
(noted inline). Narrative findings live in `RESULTS.md`; choice rationale in
`DECISIONS.md`; status brief in `notes/Briefing_Memo_2026-05-18.md`._

## 1. Question

Do **ex-ante** AI exposure measures (Felten AIOE, Brynjolfsson SML, Webb,
Eloundou GPT) predict **ex-post** US entrepreneurial activity (Census BFS
applications), and do those predictions agree with **realized** AI use
(Anthropic Economic Index)?

## 2. Outcome data (BFS)

- Source: Census BFS current vintage (restated to 2022 NAICS in the 2025 Annual
  Update). Primary outcomes: **BA** (all applications), **HBA**
  (high-propensity), **WBA** (with planned wages); secondary: projected
  formations PBF4Q/8Q.
- **Hard constraint (verified):** public **monthly BFS has no state×industry**
  cells (Census disclosure). Published grid = US×NAICS-sector×month,
  state×all-industry×month, US×NAICS-3×week. State×industry exists only annually
  via BDS.
- **Central artifact — Path A (user-ruled 2026-05-18):**
  `data/processed/bfs_national_naics_month.parquet` = US × 20 NAICS sectors ×
  month, Jan 2018–latest, one column per BFS series + regime label.
  - AEI state usage → separate **state-level strand** (`bfs_state_month`).
  - BDS `bds_state_sector_annual` → **robustness only** (annual, lagged,
    `D`-suppressed → NaN). No synthetic state×industry imputation.
- Frequency base: **unadjusted (`U`)** series (SA unavailable at the needed
  disaggregation; SA modelled later if required).

## 3. Exposure measures (ex-ante)

All five measures are now at NAICS (sector + NAICS-3) in
`data/processed/exposure_industry_long.parquet`; sector z-scores are merged
onto the panel in `bfs_national_with_exposure.parquet`.

| Measure | Native unit | Industry path (implemented) |
|---|---|---|
| AIOE (Felten) | SOC | OEWS-2025 emp-weighted; + published NAICS-4 AIIE direct |
| Eloundou GPT | O*NET-SOC (β=E1+0.5·E2, GPT-4) | O*NET-SOC→SOC6, OEWS-weighted |
| SML (B-M-R) | reconstructed SOC | see §3a; OEWS-weighted |
| Webb 2020 | occ1990dd | occ2010 chain → SOC; OEWS-weighted |
| AIIE (Felten, published) | NAICS-4 | direct; NAICS-4→3 unweighted mean |

- Standardization: **z within measure × NAICS level** (`ddof=0`).
- Roll-up recipe (AIOE, Eloundou, SML, Webb): industry exposure =
  Σ_soc emp(soc,naics)·exposure(soc) / Σ_soc emp, using **OEWS M2025**
  detailed-occupation employment; **M2018** retained for a robustness vintage.
- **Webb crosswalk (user-ruled — occ2010 chain):** occ1990dd → ddorn
  `occ2010_occ1990dd.dta` → Census-2010 occ → Census "2010→2018 Crosswalk" →
  2018 SOC → OEWS. Vintage-matched to Webb's ACS-2010 weights. Coverage 313
  SOC (occ1990dd coarser; paper-stated limitation).
- NAICS 2017(AIOE)↔2022(BFS) reconciliation: still nominal — AIIE published on
  2017 NAICS, BFS restated to 2022; treated as approximate at sector/3-digit
  (low reclass impact at this aggregation). Revisit if a 4-digit analysis is
  added.

### 3a. SML reconstruction

The openICPSR replication ships raw CrowdFlower rubric responses, not a
SOC×SML file. SML is rebuilt faithfully per the ReadMe: keep `understand`≥3;
drop zero-variance responses; reverse q22/q23 (6−x); qD=max(q15..q18);
per-DWA = median per item; SML_dwa = mean{q1–14, q19–23, qD}; DWA→task via
O*NET-30.0 Tasks-to-DWAs; task→occupation weighted by O*NET Importance (IM/5).
O*NET 30.0 used vs the original ~2017 vintage (logged; structurally stable).

## 4. Realized usage (AEI)

- Anthropic Economic Index, all 5 releases. State-level usage exists in only
  **3** (windows: 2025-08, 2025-11, 2026-02); first two releases have no
  geography.
- Measure: level-0 `usage_pct` = a state's share of US Claude.ai usage (+
  `usage_count`), z-scored within snapshot. Attached to the state-month panel
  **only on exact window months** — no interpolation.
- Caveats (carry into the paper): single platform (Claude.ai), ~1-week windows,
  share ≠ per-capita, augmentation/automation split is model-labelled.

**AEI realized-usage at industry (built; brief step 3).** AEI is the
realized-usage *comparator*, not a 6th ex-ante measure — kept in
`exposure_aei_usage_industry.parquet`, separate from the ex-ante matrix, so
the ex-ante↔realized distinction (the research question) is preserved.
Pipeline mirrors the ex-ante roll-up: AEI O*NET-task usage share (US national,
per release) → **drop `none`/`not_classified` buckets and renormalize to 100**
→ **one fixed task→SOC map = O*NET 30.0** for every release (NOT the
per-release statements, which drift SOC-2010↔2018 across reports and caused
spurious cross-release swings) → a task's usage **split across its occupations
by OEWS national employment** (user-ruled 2026-05-18; equal-split fallback if a
task's SOCs have zero OEWS emp) → OEWS-2025 employment-weighted to NAICS sector
+ NAICS-3 → z within (release, level). 4 usable releases (2025-01, 2025-08,
2025-11, 2026-02); 2025-03-27 has no clean US task-usage file (skipped).
Stable 83% task-text match every release. Post-reconciliation the cross-release
industry-usage profile correlates 0.73–0.94 (was 0.11–0.98); the naive collapse
is a vintage-block break (2025 releases on SOC-2010 vs 2026 on SOC-2018 fall to
0.11–0.32 across blocks, ≥0.90 within), NOT a 2025-09-specific anomaly — the
fixed O*NET-30 map resolves it. State×industry AEI usage is a documented future
extension (pairs with BDS state×sector).

## 5. Time regimes

`pre_chatgpt` (< 2022-11) · `chatgpt_era` (2022-11 … 2025-03) · `post_o3`
(≥ 2025-04). Encoded on every panel.

## 6. Identification (Phases 4 + 4b executed; Phase 4b is the headline — see RESULTS)

**Headline entry test = Phase 4b at NAICS-3** (`phase4b_naics3.py`, ≈79
industries, 4× sector power). TWFE `log(BA) ~ exposure_i·post_t + C(naics3)
+ C(ym)`; SE clustered by NAICS-3; inference hardened with wild-cluster
bootstrap (Rademacher, B=999, via Frisch–Waugh–Lovell projection — bincount-
vectorised cluster SE keeps it fast). Robustness column drops 2020Q1–2021Q4.
All entry-side coefficients near zero, insignificant under both cluster SE
and WCB; horse-race R² ≤ 0.008. The earlier Phase-4 sector-level results
(n=19) showed marginal positive signs for AIOE/SML at the o3 break that did
not survive better power — Phase-4b is the cleaner null. Sector Phase 4
retained as a robustness slice.

**Phase 4c — outcome-robustness (`phase4c_outcome_robustness.py`).** Prompted
by Goldschlag (2026) flagging HBA-vs-PBF4Q divergence and Tedeschi (2026)
reframing it as a solo-founder surge: re-ran the sector TWFE on **BA, HBA,
and PBF4Q** side-by-side. Coefficients move similarly across all three
outcomes (post-o3 AIOE β: BA +0.093 / HBA +0.107 / PBF +0.092, all p_wcb
> 0.10); the entry-null is robust to outcome choice. Sector-mean Δlog
2023-24 vs 2018-19 = BA +0.39, HBA +0.19, PBF +0.15 — the level gap
Goldschlag/Tedeschi describe — is a national time-series shock absorbed by
month FE, not a differential exposure effect.

On the national US×NAICS×month panel:
1. Descriptive scatters: Δlog(HBA) pre→post vs each industry exposure measure.
2. Event studies around 2022-11 (ChatGPT) and 2025-04 (o3) with industry
   exposure as continuous treatment intensity; industry + month FE.
3. TWFE: `log(outcome_it) ~ exposure_i × post_t + industry FE + month FE`,
   clustered by industry; one spec per measure, coefficients side by side.
4. Horse race: predictive R² across measures; AEI realized vs ex-ante.
5. Sign of effect documented per measure (priors point both ways:
   lower entry barriers vs. incumbent advantage / uncertainty).

Given §7's finding, report **every specification per measure** — do not
select a single instrument.

Confounds to handle explicitly: the 2020–21 BFS surge (industry-concentrated,
Decker–Haltiwanger 2023) overlapping the pre-period; NAICS 2017↔2022 breaks.

## 7. Key result so far (pre-modeling)

Cross-measure correlation, NAICS-3, OEWS-2025 weighted (n=77):

| | AIIE | AIOE | Eloundou | SML | Webb |
|---|---|---|---|---|---|
| AIOE | 0.98 | — | 0.93 | 0.51 | 0.11 |
| Eloundou | 0.92 | 0.93 | — | 0.47 | 0.15 |
| SML | 0.54 | 0.51 | 0.47 | — | −0.30 |

Three tiers, not a consensus: AIOE/Eloundou/AIIE near-collinear; SML weakly
related; **Webb near-orthogonal** (negative vs SML). The ex-ante measures do
not proxy a common "AI exposure" at industry level — measure choice can flip
which industries look exposed. This is a first-order result, not a robustness
check, and drives the per-measure design in §6.

**Horse-race preview** (reconciled) — realized AEI usage vs ex-ante, NAICS-3 r,
stable across all 4 releases: Eloundou 0.63–0.87 > AIIE≈AIOE 0.48–0.80 > SML
0.21–0.44 > **Webb 0.07–0.23**. Latest (Feb-2026): Eloundou 0.69, AIIE 0.61,
AIOE 0.61, SML 0.35, Webb 0.23. The LLM-specific predictor best tracks realized
Claude usage; patent-direction (Webb) has ~none. Directly addresses the brief's
"do predictions agree with
realized usage" question (`aei_vs_exante_correlation.csv`).

## 8. Known limitations / open items

- **No state×industry monthly outcome** (Path A; design constraint — state in
  paper). State strand is AEI usage + BDS annual.
- Webb industry coverage = 313 SOC vs ~830 SOC-native; occ1990dd is coarse and
  patent-text-based — state in paper.
- AEI geography in 3 of 5 releases only; usage = share, single platform,
  ~1-week windows.
- AIIE published on 2017 NAICS vs BFS 2022 — approximate at sector/3-digit.
- SML uses O*NET 30.0 (not the ~2017 original vintage).
- **No data sources blocked; no open check-ins. Phases 1–4 all delivered.**
  Phase 4 is exploratory & under-powered (n≈19 sectors, Path A) — near-null
  with a coherent positive sign for AI-capability measures, Webb null; see
  RESULTS "Phase 4". statsmodels/linearmodels now in the venv.
- Identification ceiling: 19 industries caps power; a credible causal design
  would need sub-sector (NAICS-3 monthly, national) or the BDS state×sector
  annual track — candidate next step beyond the brief's 4 phases.

## 10. Phase 6 — BED creative-destruction test (2026-05-19)

User dropped BLS BED (flat-file directory). Parsed in `build_bed_panel.py` to
`bed_industry_quarterly.parquet` (2000Q1–2025Q3, ~75 NAICS-3 industries +
13 BLS supersectors; sanity-matched to published BED magnitudes). **BLS
disclosure constraint:** estab births/deaths at supersector only;
NAICS-3 has job-flow components (gains/losses) only.

Test (`phase6_dynamism.py`): clean pre→post Δlog (2018–19 vs 2024–25) of BED
outcomes regressed on each ex-ante measure + AEI usage + AEI automation.
- **NAICS-3 (n≈75):** AI-capability family positively predicts job churn
  (AIIE/AIOE/Eloundou slopes ≈ +0.05, R² ≈ 0.10–0.13); AEI automation
  *negatively* predicts churn (slope −0.044, R² 0.08); SML/Webb/AEI-usage flat.
- **Supersector (n=13):** AI-capability positively predicts both estab
  **births and deaths** separately (R² ≈ 0.24–0.26); AEI automation
  negatively predicts every dynamism measure (births R²=0.30, gains R²=0.36).

Confirms the §6 model's prediction that reallocation/exit move before births
under σ<1 complementarity; substitution's negative sign requires the
incumbent-productivity reading noted in `paper/theory.md`. **Supersector
exposure aggregation refined 2026-05-19 to OEWS-2025-employment-weighted**
(was simple mean); qualitative story unchanged but R²s sharpen substantially
(estab births: AIOE 0.26→0.39, AIIE 0.26→0.33, Eloundou 0.17→0.27, AEI
automation 0.30→0.54). Published AIIE rebuilt on 2022 NAICS-3 keys via the
Census 2017→2022 concordance (`reconcile_aiie_naics.py`) — 17 only-2017 and 8
only-2022 NAICS-3 codes, a few material revisions (NAICS 325, 445).

**Phase 6b — BED panel TWFE (`phase6b_bed_panel_twfe.py`).** Symmetric-design
upgrade matching Phase 4b on the CD side. Spec
`log(Y)_it = α_i + γ_t + β·(exposure_i · post_t) + ε`, SE clustered by
industry, FWL+bincount WCB (B=999), drop-2020-21 robustness column. Outcomes:
log(gains), log(losses), log(churn) at NAICS-3; log(births), log(deaths),
log(gains), log(losses) at supersector. Significant cells under WCB:
AIOE/AIIE/Eloundou × post-o3 on log(losses) at NAICS-3 (β≈0.05-0.07,
p_wcb≤0.01); AIIE/AIOE × post-ChatGPT on log(gains) (p_wcb≤0.01); SML/Webb
× post-o3 *negative* on log(gains) (p_wcb≤0.02); AI-capability × post-
ChatGPT positive on log(estab_births) at supersector once pandemic dropped
(p_wcb≤0.03). Net: significant creative-destruction signature on the losses
side, hiring-slowdown signature for displacement measures, supersector
births sharpening with drop-pandemic.

## 9. Phase 5 — substitution → firm-life-cycle dynamism (user extension)

Q: does AEI task *substitution* (automation) drive a more dynamic firm life
cycle? Regressor `exposure_aei_automation_industry` (automation={directive,
feedback loop}; AEI task×collaboration is **global-only**, combined with US
task-usage mix + US OEWS employment → US NAICS; 3 releases). Formation-side
outcomes only (BFS): **well-powered null** — NAICS-3 n=84 R²≈0; sector n=19
faintly negative (HBA −0.064, PBF −0.072). **The creative-destruction margin
(exit, reallocation, churn) is untested** — BDS ends 2022 (pre-AEI-automation),
BFS has no exit side. **Open item / top next acquisition: BLS BED** (quarterly
establishment births+deaths by industry, current; BLS-blocked → user fetch).
Until then the question is answered only on the entry/formation margin (= no).
**This open item is now closed by Phase 8 (§10):** on the BED reallocation/churn
margin at NAICS-3, AEI substitution runs significantly *negative* post-o3 —
opposite to capability exposure.

## 10. Phase 8 — realized automation vs capability on the BED reallocation margin, NAICS-3 (`phase8_automation_naics3.py`)

Closes the §9 open item. The AEI realized-substitution share and realized-usage
intensity are time-invariant NAICS-3 z-scores, so they enter the Phase 6b panel
exactly as the ex-ante measures do: `log(Y)_it = α_i + γ_t + β·(measure_i ·
post_t) + ε`, SE clustered by NAICS-3 (≈72 clusters), FWL+bincount WCB (B=999),
drop-2020-21 column. Outcomes log(gains/losses/churn) — the same well-powered
grid as Phase 6b, now with realized AEI added alongside the five ex-ante measures.

**Result (post-o3, full sample): the opposite-sign contrast survives with power.**
Capability is positive/significant on losses (AIOE β=+0.066 p_wcb=.004; Eloundou
+0.053 p_wcb=.007) and churn (AIOE +0.044 p_wcb=.014); the AEI **automation
share** is *negative*/significant on losses (β=−0.046 p_wcb=.023) and churn
(−0.045 p_wcb=.002). Gross gains flat for all (Phase 6b's gains–losses
asymmetry). AEI raw **usage** is null throughout — it is specifically the
substitution share that runs against capability. Robust to drop-2020-21 (losses
AIOE +0.059 / AEI −0.048; churn AIOE +0.033 / AEI −0.042, p_wcb≤.024).

**Reading.** The realized-vs-potential opposite sign is *not* a supersector-
aggregation artifact: the n=12 estab-births scatter (R²=.54) has a NAICS-3
long-difference analog with the same signs but R²≈.07–.12. Outcome is gross
**job flows** (labor reallocation), distinct from BFS firm entry (Phase 4b, both
null) and from supersector establishment **births** (counts; unpublished below
supersector). Feeds paper §8.1 (Fig 6 `phase8_coefplot_naics3.png`, table
`phase8_automation_naics3.csv`).
