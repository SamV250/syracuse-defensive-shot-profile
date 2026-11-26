"""Integration tests on the regenerated outputs. Skipped if the pipeline has not been run."""
import json
import re
import subprocess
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
    for k in ("selection", "making", "ppa", "tilt_three", "tilt_three_lo", "tilt_three_hi", "making_jumper2", "n_shots", "n_games"):
        assert np.isclose(eff[k], m[k]), k


@needs_pipeline
def test_joint_draws_complete_and_consistent_with_ci(res):
    d = pd.read_csv(OUT / "adjusted_category_draws.csv")
    assert len(d) == C.N_BOOT
    for c in C.CATS:
        lo, hi = np.percentile(d[f"tilt_{c}"], [2.5, 97.5])
        assert np.isclose(lo, res["adjusted"]["main"][f"tilt_{c}_lo"]) and np.isclose(hi, res["adjusted"]["main"][f"tilt_{c}_hi"])
    assert np.allclose(d.selection + d.making, d.ppa)          # decomposition holds draw by draw


@needs_pipeline
def test_shares_sum_to_one_and_tilts_positive():
    for f, col in (("adjusted_tilt.csv", "category"), ("location_exploratory_regions.csv", "region")):
        reg = pd.read_csv(OUT / f)
        assert (reg.adj_tilt > 0).all()
        assert np.isclose(reg.share_vs_syracuse.sum(), 1.0) and np.isclose(reg.share_all_other_defenses.sum(), 1.0)


@needs_pipeline
def test_validation_counts_are_sane(res):
    v = res["data_validation"]
    assert v["duplicate_game_play_ids"] == 0 and v["box_fga_exact_match_rate"] > 0.95
    assert v["games_usable"] <= v["n_games"] and v["latest_game_date"] <= C.DATA_CUTOFF
    assert v["venue_flagged_ids"] == ["183"], "the coordinate gate should flag exactly Syracuse's arena in this snapshot"
    assert v["manifest_matches_frozen_snapshot"], "data differ from the frozen snapshot: results may not reproduce"


@needs_pipeline
def test_no_critical_check_failures_hidden(res):
    assert res["independent_verification"]["n_failed"] == 0
    assert res["geometry_validation"]["n_failed"] == len(res["geometry_validation"]["failed"])


@needs_pipeline
def test_model_beats_constant_out_of_time(res):
    m = res["model"]
    assert m["chronological/location"]["logloss"] < m["chronological/constant"]["logloss"]
    assert m["calibration_chronological_max_abs_gap"] < 0.03
    assert abs(m["transductive_geometry_logloss_diff"]) < 0.002


@needs_pipeline
def test_no_stale_outputs():
    allowed = ("adjusted_", "backtest_", "calibration_", "geometry", "location_exploratory_", "model_metrics", "placebo_", "results", "scouting_", "validation")
    stray = [p.name for p in OUT.iterdir() if not p.name.startswith(allowed)]
    assert not stray, f"unexpected/stale files in outputs/: {stray}"
    assert not list(Path("docs/previews").glob("*p3.png")), "stale 3rd-page preview"


@needs_pipeline
def test_docs_match_regenerated_results(res):
    import build_docs
    assert Path("README.md").read_text() == build_docs.render_readme(res), "README is stale: run python3 build_docs.py"
    assert Path("docs/VALIDATION.md").read_text() == build_docs.render_validation(res), "VALIDATION.md is stale"
    base, att = json.loads(Path("docs/audit_baseline_results.json").read_text()), (json.loads(Path("docs/audit_attestations.json").read_text()) if Path("docs/audit_attestations.json").exists() else {})
    assert Path("docs/RELEASE_AUDIT.md").read_text() == build_docs.render_release_audit(res, base, att), "RELEASE_AUDIT.md is stale"


@needs_pipeline
def test_reports_have_two_pages_and_match_results(res):
    import pypdfium2 as pdfium
    for tid, r in res["reports"].items():
        doc = pdfium.PdfDocument(r["pdf"])
        assert len(doc) == 2
        text = doc[0].get_textpage().get_text_bounded()
        assert f"{r['baseline_pps']:.3f}" in text and f"{r['projected_pps']:.3f}" in text
        assert "points per field-goal attempt" in text or "per field-goal attempt" in text


@needs_pipeline
def test_previews_are_rendered_from_the_final_pdfs():
    """REGRESSION (stale previews): every committed preview must equal a fresh render of its PDF page."""
    import pypdfium2 as pdfium
    previews = sorted(Path("docs/previews").glob("scouting_*_p*.png"))
    assert previews, "no previews"
    for png in previews:
        m = re.match(r"scouting_(\w+)_p(\d+)\.png", png.name)
        pdf = pdfium.PdfDocument(str(OUT / f"scouting_{m.group(1)}.pdf"))
        fresh = pdf[int(m.group(2)) - 1].render(scale=1.6).to_pil().convert("RGB")
        old = pd.DataFrame  # placeholder to keep linters quiet
        from PIL import Image
        a, b = np.asarray(fresh, float), np.asarray(Image.open(png).convert("RGB"), float)
        assert a.shape == b.shape and np.abs(a - b).max() == 0, f"{png.name} is stale"
    pdfs = sorted(OUT.glob("scouting_*.pdf"))
    assert len(previews) == 2 * len(pdfs)


def _tracked_text_files():
    files = subprocess.run(["git", "ls-files"], capture_output=True, text=True).stdout.split()
    return [Path(f) for f in files if Path(f).suffix in {".py", ".md", ".txt", ".json", ".csv", ".toml", ".yml", ".gitignore"} and Path(f).exists()]


def test_markdown_links_and_images_resolve():
    bad = []
    for md in [Path("README.md"), *Path("docs").glob("*.md")]:
        if not md.exists():
            continue
        for target in re.findall(r"\]\(([^)#\s]+)(?:#[^)]*)?\)", md.read_text()):
            if target.startswith(("http://", "https://", "mailto:")):
                continue
            if not (md.parent / target).exists() and not Path(target).exists():
                bad.append(f"{md}: {target}")
    assert not bad, bad


def test_no_local_paths_or_credentials_committed():
    pat = re.compile(r"/Users/|/home/\w+|samuelveliveli|C:\\\\Users|api[_-]?key\s*=|password\s*=|secret\s*=|gho_[A-Za-z0-9]{10,}|ghp_[A-Za-z0-9]{10,}", re.I)
    hits = []
    for f in _tracked_text_files():
        if f.name == "test_outputs_consistency.py" or f.suffix == ".csv":
            continue
        for i, line in enumerate(f.read_text(errors="ignore").splitlines(), 1):
            if pat.search(line):
                hits.append(f"{f}:{i}")
    assert not hits, hits


def test_readme_names_no_zone_attribution():
    txt = Path("README.md").read_text().lower()
    assert "2-3 zone" not in txt and "zone defense" not in txt
