# The Five Exposure Series — Provenance Bios

_Reference companion to `Methodology.md` §3. One important framing note up
front: we carry **five columns** but they come from **four research efforts**.
Felten's AIOE (occupation) and AIIE (industry) are the same paper — AIIE is the
authors' own OEWS-weighted industry roll-up of AIOE. We include published AIIE
as a benchmark; its ~0.98 correlation with our OEWS-weighted AIOE is therefore
a validation that our roll-up reproduces theirs, not an independent agreement._

## 1. Felten–Raj–Seamans AIOE (AI Occupational Exposure)

**Authors.** Edward W. Felten (Princeton — computer scientist, former U.S.
Deputy CTO), Manav Raj (then NYU Stern, now Wharton/UPenn), Robert Seamans
(NYU Stern). **Publications.** Methodological precursor: "A Method to Link
Advances in Artificial Intelligence to Occupational Abilities," *AEA Papers &
Proceedings* 108 (2018). Definitive dataset paper: "Occupational, industry, and
geographic exposure to artificial intelligence," *Strategic Management Journal*
42(12):2195–2217 (2021). Data/code public at github.com/AIOE-Data/AIOE.

**Method & period.** Takes the Electronic Frontier Foundation's *AI Progress
Measurement* project — which tracked progress across ~9–10 AI application areas
(image recognition, language modeling, etc.) over roughly **2010–2015** — and
links those application areas to the 52 O*NET *abilities* via Amazon Mechanical
Turk relevance ratings. Ability-level exposure is aggregated to occupations
(SOC). It is an **abilities-based, capability-progress** measure: what has AI
demonstrably gotten better at, mapped onto what abilities jobs require.

**Original use & relevance.** Built as a general-purpose, reusable exposure
index rather than to test one hypothesis; the authors validated it by showing
2010–2015 AI advances tracked subsequent O*NET occupational-description
updates, and found no clear AIOE–employment relationship overall. For us it is
the most "industry-native" of the set (the authors publish AIIE directly) and
the cleanest SOC join.

## 2. Felten–Raj–Seamans AIIE (AI Industry Exposure) — *published benchmark*

Same authors, same 2021 *SMJ* paper. **Not an independent measure:** AIIE is
AIOE aggregated to 4-digit NAICS using BLS OEWS occupational employment shares
— precisely the roll-up procedure we replicate for the other SOC-keyed series.

We include the authors' *published* NAICS-4 AIIE strictly as a control: it lets
us confirm our OEWS-weighting pipeline reproduces theirs. The ~0.98 correlation
with our independently rolled-up AIOE is the expected, near-mechanical result
and should be read as pipeline validation, not as four-way measure consensus.
Treat AIOE and AIIE as one source when interpreting the correlation matrix.

## 3. Brynjolfsson–Mitchell–Rock SML (Suitability for Machine Learning)

**Authors.** Erik Brynjolfsson (then MIT Sloan / Initiative on the Digital
Economy; now Stanford Digital Economy Lab & HAI), Tom Mitchell (CMU — a
foundational machine-learning researcher), Daniel Rock (then MIT, now
Wharton/UPenn). **Publication.** "What Can Machines Learn, and What Does It Mean
for Occupations and the Economy?", *AEA Papers & Proceedings* 108:43–47 (2018),
with the longer companion "The Technological Content of Occupational Change"
(2018, unpublished). Replication: openICPSR 114436.

**Method & period.** Applies the 23-item rubric from Brynjolfsson & Mitchell
(2017, *Science*) for whether a task is suitable for **supervised machine
learning** (well-defined inputs→outputs, tolerant of error, ample data, etc.).
Crowd workers (CrowdFlower, ≥7 raters per detailed work activity) scored
**2,069 work activities / 18,156 tasks / 964 occupations** in O*NET; scoring
ran ~**2017–2018** and reflects mid-2010s deep-learning capabilities —
distinctly **pre-LLM**. (We reconstruct the SOC-level index faithfully from the
raw rubric per the replication ReadMe; see `Methodology.md` §3a.)

**Original use & relevance.** The point was qualitative: ML potential is
unevenly distributed *within* occupations, so the story is task re-bundling and
job redesign, not wholesale occupational automation. Conceptually it measures a
*different construct* than the AI-progress family — "is this task ML-shaped?"
not "has AI advanced here?" — which is exactly why it correlates only ~0.5 with
AIOE/Eloundou in our matrix.

## 4. Webb (2020) AI / Software / Robot Exposure

**Author.** Michael Webb (Stanford economics PhD; this was his job-market
paper). **Publication.** "The Impact of Artificial Intelligence on the Labor
Market," working paper Jan 2020 (SSRN 3482150); empirical companion NBER
w28257, "AI and Jobs: Evidence from Online Vacancies."

**Method & period.** Constructs exposure from the textual overlap between
verb–noun pairs in job task descriptions (O*NET) and the text of **patents**,
computed *separately* for AI, software, and robots, then aggregated task→
occupation. AI exposure reflects the direction of **global AI patents through
roughly 2018**; software and robots are calibrated on their historical
diffusion episodes. Occupations are keyed to **occ1990dd** (Autor–Dorn's
consistent Census scheme) — hence the crosswalk chain we built to reach SOC.

**Original use & relevance.** Webb validated the method on the software and
robot episodes (highly exposed occupations saw employment/wage declines), then
extrapolated to AI, concluding AI is aimed at **high-skilled** occupations and
would compress 90:10 wage inequality. It captures *what inventors are directing
AI at* rather than realized capability — a forward-looking, patent-direction
construct. In our matrix Webb is the outlier (≈0.1 with the AI family, −0.3
with SML), which is consistent with its distinct methodology and skill gradient.

## 5. Eloundou–Manning–Mishkin–Rock GPT Exposure

**Authors.** Tyna Eloundou (OpenAI), Sam Manning (OpenAI / OpenResearch),
Pamela Mishkin (OpenAI; corresponding), Daniel Rock (Wharton/UPenn — the same
Rock as SML, a useful through-line). **Publication.** "GPTs are GPTs: An Early
Look at the Labor Market Impact Potential of Large Language Models,"
arXiv:2303.10130 (March 2023; v5 Aug 2023); subsequently in *Science* (2024).
Data/code at github.com/openai/GPTs-are-GPTs.

**Method & period.** A rubric scoring each O*NET task's exposure to LLMs —
E0/E1/E2 (no access / direct LLM / LLM-plus-tooling) — applied by **both human
annotators and GPT-4 as a classifier**. Reflects **GPT-3.5/GPT-4-era**
capabilities, early **2023**. Our headline is β = E1 + 0.5·E2 (GPT-4 variant),
mapped O*NET-SOC → SOC.

**Original use & relevance.** Estimated that ~80% of U.S. workers have ≥10% of
tasks exposed and ~19% have ≥50%, with **higher-wage** jobs *more* exposed —
the opposite skill gradient to SML/Webb — and argued LLMs are a general-purpose
technology. It is explicitly in the lineage of SML/Felten/Webb but is the only
LLM-specific, ChatGPT-vintage measure, making it the most relevant to our
Nov-2022 (ChatGPT) and Apr-2025 (o3) event windows.

---

### One-line takeaway for the matrix

Four research efforts, three constructs: **capability-progress** (Felten
AIOE/AIIE), **LLM-task-rubric** (Eloundou), **ML-suitability rubric** (SML),
and **patent-direction** (Webb). AIOE/AIIE/Eloundou converge at industry level;
SML and especially Webb measure something materially different — the reason
measure choice, not just specification, will move our results.
