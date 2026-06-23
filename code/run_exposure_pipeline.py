"""Orchestrator — rebuild the exposure stack in the one correct order.

Audit fix (M4): `data/processed/exposure_industry_long.parquet` is assembled
by sequential read -> append -> overwrite across several scripts, and the
canonical AIIE depends on `reconcile_aiie_naics.py` running AFTER
`build_industry_exposure.py` (otherwise the simple NAICS-4->3 mean survives
instead of the 2017->2022-reconciled series). Nothing else enforces that
order. Run THIS script instead of the individual builders to guarantee the
order, then it asserts that the stored AIIE is the reconciled series.

Usage:  .venv/Scripts/python.exe code/run_exposure_pipeline.py
"""

from __future__ import annotations

import pathlib
import subprocess
import sys

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
PY = sys.executable

# Dependency-ordered exposure chain. reconcile_aiie_naics.py MUST come after
# build_industry_exposure.py; build_panel_naics3.py MUST come last (it consumes
# the finished exposure_industry_long).
EXPOSURE_CHAIN = [
    "build_oews_weights.py",       # OEWS industry x occ employment weights
    "build_exposure.py",           # SOC-level AIOE / Eloundou / AIIE-4d inputs
    "build_industry_exposure.py",  # -> exposure_industry_long (AIOE, Eloundou, AIIE-simple)
    "build_sml_exposure.py",       # + SML
    "build_webb_exposure.py",      # Webb occ1990dd (occupation level)
    "build_webb_industry.py",      # + Webb_AI (industry)
    "reconcile_aiie_naics.py",     # AIIE -> 2017->2022 reconciled  (LAST on AIIE)
    "build_aei_industry_usage.py",
    "build_aei_automation.py",
    "build_panel_naics3.py",       # consumes the finished exposure file
]


def _run(script: str) -> None:
    print(f"\n=== {script} ===", flush=True)
    r = subprocess.run([PY, str(ROOT / "code" / script)], cwd=str(ROOT))
    if r.returncode != 0:
        raise SystemExit(f"FAILED at {script} (exit {r.returncode})")


def assert_aiie_reconciled() -> None:
    """Confirm exposure_industry_long carries the reconciled (2022) AIIE."""
    sys.path.insert(0, str(ROOT / "code"))
    from reconcile_aiie_naics import aiie_reconciled_naics3

    rec = aiie_reconciled_naics3().set_index("naics3").aiie_2022
    ex = pd.read_parquet(PROC / "exposure_industry_long.parquet")
    cur = (ex[(ex.measure == "AIIE_published") & (ex.naics_level == "naics3")]
           .set_index("naics").exposure)
    common = rec.index.intersection(cur.index)
    if len(common) < 0.9 * len(rec):
        raise SystemExit(
            f"AIIE naics3 set ({len(cur)}) does not match the reconciled set "
            f"({len(rec)}); did reconcile_aiie_naics.py run last?")
    corr = float(np.corrcoef(rec.loc[common], cur.loc[common])[0, 1])
    print(f"\nAIIE reconciliation check: {len(common)} NAICS-3 codes, "
          f"corr(stored, reconciled) = {corr:.5f}")
    if corr <= 0.999:
        raise SystemExit("stored AIIE is NOT the reconciled series — "
                         "rerun in the order defined by EXPOSURE_CHAIN.")
    print("OK -- exposure_industry_long carries the reconciled (2022) AIIE.")


if __name__ == "__main__":
    print("Rebuilding the exposure stack in canonical order:")
    for s in EXPOSURE_CHAIN:
        _run(s)
    assert_aiie_reconciled()
    print("\nExposure pipeline rebuilt and verified.")
