"""Integration tests on the regenerated outputs. Skipped if the pipeline has not been run."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import config as C

OUT = Path("outputs")
needs_pipeline = pytest.mark.skipif(not (OUT / "results.json").exists(), reason="run the pipeline first")


@pytest.fixture(scope="module")
def res():
    return json.loads((OUT / "results.json").read_text())


@needs_pipeline
def test_effects_csv_matches_results(res):
    eff = pd.read_csv(OUT / "adjusted_effects.csv").iloc[0]
    m = res["adjusted"]["main"]
    for k in ("selection", "selection_lo", "selection_hi", "making", "tilt_corner3", "n_shots", "n_games"):
        assert np.isclose(eff[k], m[k]), k


@needs_pipeline
def test_joint_draws_complete_and_consistent_with_tilt_ci(res):
    d = pd.read_csv(OUT / "adjusted_tilt_draws.csv")
    assert len(d) == C.N_BOOT
    for r in C.REGIONS:
        lo, hi = np.percentile(d[f"tilt_{r}"], [2.5, 97.5])
        assert np.isclose(lo, res["adjusted"]["main"][f"tilt_{r}_lo"]) and np.isclose(hi, res["adjusted"]["main"][f"tilt_{r}_hi"])


@needs_pipeline
def test_tilts_are_positive_and_region_shares_sum_to_one():
    reg = pd.read_csv(OUT / "adjusted_tilt.csv")
    assert (reg.adj_tilt > 0).all()
    assert np.isclose(reg.share_vs_syracuse.sum(), 1.0) and np.isclose(reg.share_all_other_defenses.sum(), 1.0)


@needs_pipeline
def test_validation_counts_are_sane(res):
    v = res["data_validation"]
    assert v["duplicate_game_play_ids"] == 0
    assert v["box_fga_exact_match_rate"] > 0.95
    assert v["games_usable"] <= v["n_games"]
    assert v["latest_game_date"] <= C.DATA_CUTOFF


@needs_pipeline
def test_model_beats_constant_out_of_time(res):
    m = res["model"]
    assert m["chronological/location"]["logloss"] < m["chronological/constant"]["logloss"]
    assert m["calibration_chronological_max_abs_gap"] < 0.03


@needs_pipeline
def test_no_stale_outputs():
    allowed_prefix = ("adjusted_", "backtest_", "calibration_", "geometry", "model_metrics", "results", "scouting_", "validation")
    stray = [p.name for p in OUT.iterdir() if not p.name.startswith(allowed_prefix)]
    assert not stray, f"unexpected/stale files in outputs/: {stray}"


@needs_pipeline
def test_readme_numbers_match_regenerated_results(res):
    import build_docs
    readme = Path("README.md").read_text()
    assert readme == build_docs.render_readme(res), "README is stale: run python3 build_docs.py"
    assert Path("docs/VALIDATION.md").read_text() == build_docs.render_validation(res), "VALIDATION.md is stale"


@needs_pipeline
def test_every_report_pdf_has_two_pages_and_reported_interval_matches(res):
    import pypdfium2 as pdfium
    for tid, r in res["reports"].items():
        doc = pdfium.PdfDocument(r["pdf"])
        assert len(doc) == 2
        text = doc[0].get_textpage().get_text_range()
        assert f"{r['baseline_pps']:.3f}" in text and f"{r['projected_pps']:.3f}" in text
