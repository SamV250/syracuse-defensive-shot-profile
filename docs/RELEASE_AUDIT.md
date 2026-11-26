# Release audit

Audit of `SamV250/syracuse-defensive-shot-profile` before sharing. Scope: correctness, leakage, reproducibility, basketball validity and presentation. Status words: PASS, FAIL, PARTIAL, NOT VERIFIED.
Nothing is marked PASS unless the evidence column shows a test, a number or an inspection that was actually performed.

## Verdict

**READY WITH CAVEATS.** No unresolved critical or high-severity defect remains: the critical data defect (non-comparable coordinates at Syracuse's home arena) was found, gated and the headline rebuilt on coordinate-free categories; leakage paths were closed and are covered by regression tests (three mutation-checked); every headline number was re-derived by separately written code (52/52) and the project reproduces byte-for-byte from a clean clone on Python 3.13 and 3.11. Caveats a reader must keep in mind: (1) two supported findings only, on 39 games, as associations, with no scheme labels; (2) the scouting projection could not be shown to forecast better than an opponent's own record; (3) 2 monthly geometry-stability checks still fail (exploratory location tier only); (4) location analysis against Syracuse rests on 15 away games and shows nothing; (5) the PDFs are letter-page documents whose text is too small to read on a phone without zooming (GitHub rendering of the README itself was verified on desktop and an emulated phone).

**What the audit found, in one paragraph.** The first published version's headline findings (corner threes 0.37x, short non-rim twos 1.45x, shot-selection -0.032, a significant shot-mix backtest gain) were artifacts of one venue's non-comparable shot coordinates (Syracuse's home arena), not defensive effects.
After gating that venue and rebuilding the headline on coordinate-free shot categories, two findings remain and are robust: opponents take fewer threes against Syracuse, and make two-point jump shots worse than expected. The scouting projection cannot be shown to forecast better than an opponent's own record.

## Before vs after (14e9226 -> this release)

| Headline | Before (14e9226) | After | Why it changed |
|---|---|---|---|
| Shot-selection effect (points/shot, location model) | -0.032 [-0.049, -0.014] | -0.002 [-0.011, +0.006] (category-based) | Before: driven by the artifact venue |
| Corner-three relative frequency | 0.37x [0.22, 0.54] | removed (location tier: 0.80x [0.61, 1.01], 932 FGA) | Artifact: Syracuse-arena coordinates contain no corner threes |
| Short non-rim two relative frequency | 1.45x [1.28, 1.64] | removed (location tier: 1.14x [0.93, 1.40]) | Artifact |
| Backtest shot-mix log-score gain / shot | +0.0390 [+0.0135, +0.0636] | +0.0033 [-0.0016, +0.0081] | The old gain was the model learning the venue artifact |
| Backtest MAE: projection minus opponent's own record | +0.001 [-0.009, +0.010] | -0.002 [-0.004, +0.002] | Unchanged in substance: no game-level gain |
| New: three-point relative frequency | not reported | 0.89x [0.84, 0.94] | Coordinate-free; consistent home and away |
| New: two-point jump shots, actual minus expected (pts/attempt) | not reported | -0.149 [-0.237, -0.063] | Lowest of 18 ACC defenses; robust to every specification |

### Adversarial review: the five strongest objections

**1. "The effect is a schedule artifact: opponents just face a tougher defense than in their other games."** *Constrains, does not invalidate.* Each team is compared with itself in the same season; venue-matched baselines; ACC placebo (identical analysis, each other ACC defense treated): Syracuse's three-point relative frequency 0.89x ranks 2/18; two-point jump-shot actual-minus-expected -0.149 ranks 1/18 (others -0.031 median, sd 0.038). The placebo also shows the overall points/shot drop (-0.050) is typical for ACC defenses (others median -0.028), so that number is *not* claimed. Remaining: opposition-quality differences between a team's ACC-level and other games are only partly captured by the placebo.

**2. "The coordinates differ by venue."** *Would have invalidated the first version; now handled.* This objection found a real defect: Syracuse's arena has no comparable coordinates. Gate + coordinate-free headline. Consistency check: three-point tilt is identical at Syracuse (0.89x) and on the road (0.89x). Remaining: location conclusions are untestable beyond 15 away games.

**3. "Game state, garbage time and transition."** *Constrains.* Garbage-time exclusion (pre-specified: 2nd half, margin >= 20 with <= 10:00 left, or >= 15 with <= 5:00): three-point tilt 0.89x, jump-shot effect -0.156. Transition/early-clock opportunities are not in the feed: cannot be tested; listed as film questions. Remaining: score and foul context beyond garbage time are not controlled.

**4. "Small sample, dependence and multiplicity."** *Constrains.* 39 Syracuse games; nested bootstrap over games with an opponent-cluster variant (CI unchanged to 3 decimals); Holm correction across the three categories (jump-shot making p = 0.006); seasons reported separately (2026-27 has only 7 games). Remaining: this is one team in two seasons; no preregistration; the jump-shot finding was identified after exploring several categories.

**5. "Roster changes and shot-type labels."** *Constrains.* Baselines are team-season (not career); min-baseline sensitivity 50-400 shots changes nothing material. ESPN's `JumpShot` category mixes pull-ups, floaters and elbow shots, and the scorer's labelling could differ by venue: the home/away split of the jump-shot effect is -0.122 at Syracuse vs -0.181 on the road (both negative). Remaining: whether a labelling convention contributes cannot be ruled out from play-by-play; film can.


## Check table

| Check | Status | Evidence | Remaining limitation |
|---|---|---|---|
| Repository description no longer attributes results to Syracuse's 2-3 zone | **PASS** | Updated with `gh repo edit` at the start of the audit; `gh repo view` now returns: "Opponent shot profiles against Syracuse (public ESPN play-by-play, 2025-27): shot-quality model, team-season-adjusted shot-selection analysis, walk-forward backtest, two-page scouting reports. Descriptive; no scheme labels." | Description is GitHub metadata, outside the code |
| Geometry calibration uses only training data in prospective validation | **PASS** | `fit_fold` refits geometry on each training split (test `test_fit_fold_refits_geometry_on_training_rows_only`); geometry log-loss effect of global vs refit: +0.0000. Backtest uses coordinate-free categories, so no geometry is involved. | Descriptive (non-prospective) analyses still fit geometry on all data; effect bounded by the perturbation test |
| Chronological validation strictly separates dates, incl. same-day games | **PASS** | Blocks cut on US/Eastern calendar days; assertion `train.day.max() < test.day.min()`; regression tests + mutation check (old game-count blocking is caught) | Day is the tip-off date; games are not split intra-day |
| Grouped-CV constant baseline uses training-fold observations only | **PASS** | `grouped_cv` returns per-fold training make rate; test `test_grouped_cv_constant_baseline_uses_training_fold_only`; mutation check catches the old full-sample baseline | None |
| Same-season vs pooled-season backtest: choice justified | **PASS** | Primary = same-season (basketball rationale: roster turnover; matches deployed `report.py`). Same-season: 29 games, MAE diff -0.002 [-0.004, +0.002], log-score +0.0033 [-0.0016, +0.0081]. Pooled: 31 games, 0.000 [-0.002, +0.002], +0.0025 [-0.0022, +0.0070]. Same conclusion. | Choice was made after seeing both; disclosed. Results do not depend on it |
| Audit of every preprocessing/feature/model/forecast step for leakage | **PASS** | Shooter skill (training-only, test); geometry (per-fold); baselines (per-fold); chronology (day-strict); backtest tilt/league/opponent (pre-game only, test with perturbed future); outcome-dependent columns excluded from model inputs (`FORBIDDEN_FEATURES` test); hyper-parameters fixed in `config.py` before backtests | Shrinkage constants (k=30, 50) were chosen a priori but not formally cross-validated |
| Bootstrap preserves game dependence and joint uncertainty | **PASS** | Syracuse games and each baseline team-season's games resampled as clusters; opponent-cluster sensitivity; joint draws of every statistic saved and used by `report.py`; test of cross-category correlation | Only 39 Syracuse games; opponent-cluster CI equals game-cluster CI to 3 decimals |
| Two outstanding geometry failures investigated | **PARTIAL** | Landmarks (arc top, corner line, rim anchor, wing edge) are stable by month; fit was weakly identified (flat along hoop_y + R) so it now solves from stable landmarks: season/half fits identical, arc top range 0.00. 2 monthly stability check(s) still FAIL (range 0.45 vs 0.30 allowed). Excluding the artifact venue did not change them. | Monthly hoop_y/R wander by 0.45; tilts move <= 0.085; affects only exploratory tier |
| CRITICAL: Syracuse home-arena coordinates comparable to other venues | **FAIL (found, gated)** | 1.0% corner-three share vs median 19.9%; 21/24 games with zero corner attempts; 1 of 190 venues. Validity gate added; headline results made coordinate-free. | Cause unknown; gate is empirical; location analysis limited to 15 away games |
| Headline results recomputed independently | **PASS** | 52/52 separately coded checks match (counts, shares, tilts, decomposition, seasons, sensitivities, bootstrap CIs, backtest, PDFs). First run had 1 mismatch (analysis-FGA count compared with the valid-venue subset: a wrong comparison, not a data error); fixed and both counts checked. | GBM metrics and geometry fit are not independently re-implemented (checked by deterministic re-run only) |
| Numbers agree across README, VALIDATION, CSV, JSON, figures, PDFs | **PASS** | README and VALIDATION are generated from `results.json` and a test fails on drift; CSV vs JSON tests; key numbers extracted from each PDF's text and compared; previews re-rendered from the final PDFs and compared pixel-for-pixel by test | Hand-written prose in this file is not machine-checked |
| Court dimensions, 3-pt lines, basket location appropriate for NCAA men's basketball | **PASS** | Arc 22 ft 1 3/4 in, corner 21 ft 8 in, hoop 5.25 ft from baseline, lane 12 ft, FT line 19 ft; fitted scale 0.998 units/ft from arc and 1.015 from corner line; baseline y -3.34 matches observed min y | Lane and free-throw line on report courts are nominal, not data-validated |
| Regions mean what they say; PPA not confused with per-possession | **PASS** | Headline uses three / layup-dunk-tip / two-point jumper; location regions renamed (short non-rim 2 is a radial 4-10 ft band, not the lane); every report/README states points are per field-goal attempt; relative (x) and percentage-point changes both shown | ESPN `JumpShot` includes floaters and pull-ups; category cannot separate them (film question) |
| Model shot quality distinguished from actual efficiency; no causal language | **PASS** | Report page 2 separates model xPts (location/type, no defender information) from actual points; 'association, not causation' stated; no zone classification anywhere | Model cannot see defenders, tempo or shot clock |
| Coaching claims supported or framed as film questions | **PASS** | Reports state supported / suggestive / not established; tactics appear only as film-review questions | No recommendations are made |
| All PDFs visually inspected (every page) | **PASS** | All 4 pages (Oklahoma p1-p2, Duke p1-p2) were rendered from the committed PDFs with pypdfium2 and viewed after the final regeneration; `test_previews_are_rendered_from_the_final_pdfs` proves the committed PNGs are pixel-identical to the PDFs. Defects found by inspection and fixed: overlapping column headers (2 tables), chart legend overlapping a bar, '-0.000', overflow to 3-4 pages, a stale 3-page layout. Charts exist only inside the PDFs (no separate figure files). | Inspected by the auditing model, not a human; other PDF viewers/fonts not tested |
| README and reports readable on desktop and mobile | **PARTIAL** | Checked on GitHub in the built-in browser at commits 679d2a9 and 005cdcf: desktop width and an emulated 375x812 mobile viewport. README image loaded (980 px wide) and all 8 README links resolve (a PDF blob page returned HTTP 429 only under rapid scripted fetching; it opens normally in the browser and its raw URL returns 200). The mobile check at 679d2a9 found the three-column findings table clipped at 375 px; it was replaced by bullets in 005cdcf and rechecked on mobile and desktop: README renders cleanly in both. | Emulated viewport only (no physical phone). The report preview embedded in the README shrinks to illegible text at phone width (the PDFs use 7-9 pt text on US-letter pages), so phone readers must tap through and zoom; the README's own text carries the headline findings for that reason |
| Clean-clone reproduction with documented commands | **PASS** | Fresh clone of fc3a15b, new virtualenv (Python 3.13.2), `pip install -r requirements-dev.txt`, `python3 run_all.py` with an empty cache: 1,393 games / 217,719 shooting plays re-downloaded (0 failures); 52/52 independent checks and 59/59 tests passed; every CSV, results.json, README and VALIDATION.md byte-identical to the committed files; PDFs identical in text and pixels (only embedded metadata differs) | Run at commit fc3a15b; later commits only add audit/attestation documents. Exact reproduction assumes ESPN has not revised history (the data fingerprint matched at audit time) |
| Python version compatibility | **PASS** | Fresh clone of fc3a15b, new Python 3.11.9 virtualenv, `pip install -r requirements-dev.txt`, `run_all.py --skip-ingest`: 59 tests passed; results.json and README byte-identical to the Python 3.13 run; PDFs identical in text and pixels | Python 3.12 and non-macOS platforms not tested |
| Automated tests | **PASS** | 59 tests collected. In the pipeline run, 46 unit tests passed and 0 failed (geometry recovery on synthetic courts, leakage controls, strict chronological blocks, per-fold geometry refit, fold-only baselines, venue gate, parsing, validation assertions, tilt estimator on planted effects, joint-draw correlation, cluster bootstrap, backtest no-future-information incl. same-day). The remaining 13 output-consistency tests (CSV vs JSON, draws, no stale outputs, README/VALIDATION numbers, previews rendered from the final PDFs, links, no local paths) run after the docs are built; `run_all.py` fails if any test fails. | Synthetic-data tests prove estimators, not real-world validity |
| Hygiene: no local paths, credentials, stale outputs, undocumented steps | **PASS** | `test_no_local_paths_or_credentials_committed` scans every tracked text file (57 tracked files in total, including images and PDFs) (no local paths or tokens; the ESPN endpoints are unauthenticated); `test_no_stale_outputs` and the preview test pass; `git ls-files` shows no temporary files; `data/` and caches are gitignored; the README commands were executed verbatim in the clean clones; no manual steps are required | None |
| Frozen-data vs live-refresh reproducibility documented | **PASS** | `docs/data_manifest.json` fingerprint matches the data used; mismatch is reported by `validate_data.py` | ESPN may revise history; exact reproduction then requires the frozen snapshot, which is not redistributed |

## Numerical discrepancies discovered during the audit

- Corner-three share at Syracuse's arena 1.0% vs 19.9% typical (the critical finding above).
- Home/away split of the old location-based selection effect: -0.045 at Syracuse vs +0.001 on the road, which is what exposed the artifact (computed during the audit with the old code; the old numbers are in `docs/audit_baseline_results.json`).
- Old joint (hoop_y, radius) geometry search varied by up to 1.05 / 0.89 units across seasons while every landmark was stable: weak identification, replaced by a landmark-based solve.
- Independent-verification first run: 1 mismatch (comparing the analysis-FGA count with the valid-venue subset); corrected check.
- Chronological blocks changed sample size from 124,483 to 122,745 test FGA after cutting blocks on calendar days and gating the venue.
- Assist wording changed mid-2025-26 in ESPN's text (fixed earlier and guarded by an assertion).

## Commands executed

```
python3 ingest.py                         # fresh download into an empty cache (1,393 games, 0 failures)
python3 validate_data.py [--freeze]       # reconciliation, venue gate, manifest
python3 validate_geometry.py              # geometry checks (24-25 checks)
python3 model.py ; python3 adjusted.py ; python3 backtest.py
python3 report.py 201 150 ; python3 render_previews.py
python3 verify_independent.py             # separate re-computation
python3 build_docs.py ; python3 -m pytest tests -q
python3 run_all.py                        # in a fresh clone + fresh venv (see Clean-clone row)
```

## Files changed relative to 14e9226

See `git diff --stat 14e9226 HEAD`. Principal changes: `validate_data.py` (venue gate, manifest), `features.py` (xy-valid flag, coordinate-free categories, game state, day-based blocks), `geometry.py` (landmark fit), `model.py` (per-fold geometry, fold-only baselines, strict chronology),
`adjusted.py` (two tiers, cluster bootstrap, placebo, extra specifications), `scouting.py`/`backtest.py`/`report.py` (category projection, same-season primary), `verify_independent.py` (new), `build_docs.py`, tests and docs.
