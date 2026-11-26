# Validation report

Everything here is generated from `outputs/results.json` by `build_docs.py`. Failed checks are listed, not hidden.
Data cutoff: **2026-11-26**. Snapshot: 1,393 games, 217,719 shooting plays, 163,199 FGA.

## 1. Box-score reconciliation (official totals vs. play-by-play)

| Metric | Result |
|---|---|
| Team-games reconciled | 2,786 |
| FGA exact match | 98.64% |
| FGM exact match | 99.17% |
| 3PA exact match | 99.03% |
| FTA exact match | 99.46% |
| Total FGA: plays vs official | 163,143 vs 163,732 (plays are 0.36% fewer) |
| Team-games with FGA mismatch | 38 (25 with fewer plays than box, 13 with more); mean abs difference 21.0 FGA |
| Games excluded (any of FGA, FGM, 3PA, 3PM differs from box score for either team) | 39 of 1,393 |
| Games excluded (coordinate coverage < 95%) | 0 |
| Games used | 1,354 |

Policy: a game is used only if both teams' FGA, FGM, 3PA and 3PM equal the box score and >= 95% of its field goals carry coordinates. Per-game detail: `outputs/validation/game_usability.csv`, `box_score_reconciliation.csv`.

## 2. Duplicates, missing values, parsing

| Check | Result |
|---|---|
| Duplicate (game, play id) rows | 0 |
| Duplicate (game, sequence number) rows | 0 |
| FGA sharing game/period/clock/shooter/text with another play (distinct play ids; plausible rapid sequences) | 100; of these also identical x,y: 9 (retained, immaterial) |
| FGA missing coordinates (all games / used games) | 0.00% / 0.00% |
| FGA with ESPN `pointsAttempted` = 0 | 978 (340 are made/missed threes by text; 2 vs 3 is parsed from text when the field is 0) |
| `pointsAttempted` = 3 without three-point wording | 25 (treated as threes; ESPN's field is trusted when it says 3) |
| Assisted share of made FG (overall / worst month) | 52.2% / 51.0% (guard fails the pipeline outside 35-80%) |
| Shooter name parse rate | 99.998% |

## 3. Court geometry and shot classification

Fitted geometry: hoop (25.00, 1.55), arc radius 22.51, corner line 22.00 units from centre,
scale 1.016 units/ft (arc) vs 1.015 (corner line); arc/corner break 6.29; baseline y = -3.79.

| Check | Value | Expectation | Result |
|---|---|---|---|
| fit stability: hoop_y range across the two seasons | 0.0000 | <= 0.3 units | PASS |
| fit stability: arc radius range across the two seasons | 0.0330 | <= 0.3 units | PASS |
| fit stability: hoop_y range across seasons, halves AND months | 0.6500 | <= 0.3 units | FAIL |
| fit stability: arc radius range across seasons, halves AND months | 0.6980 | <= 0.3 units | FAIL |
| fit stability: arc TOP (hoop_y + radius) range across all refits | 0.0780 | <= 0.3 units | PASS |
| scale cross-check |arc - corner| (units/ft) | 0.0009 | <= 0.03 | PASS |
| fitted scale vs 1.0 (coordinates ~ feet) | 1.0162 | within 0.9-1.1 | PASS |
| arc/corner break distance from hoop (ft) vs NCAA 4.6 ft | 4.6678 | 4.0-5.2 ft | PASS |
| fitted baseline_y vs min observed y | -3.7852 | min y within 2 units of baseline | PASS |
| two/three label agrees with fitted line (all FGA) | 0.9965 | >= 0.98 | PASS |
| labelled 3PA inside fitted line | 0.0088 | <= 0.02 | PASS |
| labelled 2PA beyond fitted line | 0.0000 | <= 0.005 | PASS |
| label agreement, line fitted on 2025-26 applied to 2026-27 | 0.9962 | >= 0.98 | PASS |
| dunks beyond 6 ft | 0.0101 | <= 0.05 | PASS |
| tip shots beyond 6 ft | 0.0000 | <= 0.05 | PASS |
| layups beyond 10 ft | 0.0021 | <= 0.03 | PASS |
| jump shots inside 2 ft | 0.0041 | <= 0.03 | PASS |
| median made-dunk location vs fitted hoop (ft) | 0.4428 | <= 1.5 ft | PASS |
| FGA beyond fitted baseline (y < baseline - 0.5) | 0.0000 | <= 0.005 | PASS |
| FGA at x boundary (0 or 50) | 0.0005 | <= 0.002 | PASS |
| FGA at y==0 (integer-grid bin, not clamping) | 0.0359 | informational | PASS |
| FGA excluded as backcourt (y >= 47) or no shooter | 53 | informational | PASS |
| every region has >= 3% of FGA | 0.0859 | >= 0.03 | PASS |
| max change in any region tilt under perturbed geometry | 0.0558 | <= 0.10 | PASS |

Notes on the failures: 2 check(s) failed.
- **fit stability: hoop_y range across seasons, halves AND months**
- **fit stability: arc radius range across seasons, halves AND months**

*Diagnosis.* By season the fit is stable. Monthly/half-season refits differ because the hoop y-coordinate and arc radius are only weakly identified separately in some sub-periods (they trade off along hoop_y + radius, the arc top, which is stable). Monthly refits (2025-11: hoop_y 1.45, R 22.61; 2025-12: hoop_y 1.50, R 22.51; 2026-01: hoop_y 1.60, R 22.49; 2026-02: hoop_y 2.10, R 21.91; 2026-11: hoop_y 1.55, R 22.54). The decisive test is impact: region tilts move by at most 0.056 under geometry perturbations of the observed spread, and the corner-line/arc scale agree to within 0.0009.
The classification check is **in-sample** for the two/three label (the line is fitted on those labels); the 2025-26 -> 2026-27 row is out-of-sample. The lane and free-throw line drawn on report courts use nominal NCAA dimensions at the fitted scale and are not independently validated.

## 4. Model validation

| Validation | Model | Test FGA | Log loss | Brier | AUC |
|---|---|---|---|---|---|
| 5-fold CV grouped by game | constant | 156759 | 0.6866 | 0.2467 | 0.500 |
| 5-fold CV grouped by game | location | 156759 | 0.6422 | 0.2258 | 0.647 |
| 5-fold CV grouped by game | location+shooter | 156759 | 0.6416 | 0.2255 | 0.649 |
| Forward-chaining (train on earlier games only) | constant | 124483 | 0.6871 | 0.2470 | 0.500 |
| Forward-chaining (train on earlier games only) | location | 124483 | 0.6440 | 0.2266 | 0.644 |
| Forward-chaining (train on earlier games only) | location+shooter | 124483 | 0.6438 | 0.2266 | 0.645 |
| Train 2025-26, test 2026-27 | constant | 31081 | 0.6853 | 0.2461 | 0.500 |
| Train 2025-26, test 2026-27 | location | 31081 | 0.6393 | 0.2243 | 0.654 |
| Train 2025-26, test 2026-27 | location+shooter | 31081 | 0.6387 | 0.2241 | 0.656 |

Leakage controls: shooter skill is computed from training observations only (`model.SkillTable`); tested in `tests/test_model_leakage.py` (flipping every held-out outcome leaves held-out skill unchanged). Chronological validation asserts `train.date.max() <= test.date.min()`.

## 5. Opponent adjustment and sensitivity

| Specification | Syracuse FGA | Games | Team-seasons | Shot selection (pts/shot) | Shot making (pts/shot) |
|---|---|---|---|---|---|
| main (team-season, all seasons) | 2335 | 39 | 36 | -0.032 [-0.049, -0.014] | -0.019 [-0.069, +0.032] |
| season 2025-26 only | 1915 | 32 | 29 | -0.024 [-0.041, -0.005] | -0.019 [-0.074, +0.035] |
| season 2026-27 only | 420 | 7 | 7 | -0.068 [-0.105, -0.031] | -0.021 [-0.145, +0.129] |
| min baseline shots = 50 | 2335 | 39 | 36 | -0.032 [-0.048, -0.015] | -0.019 [-0.068, +0.033] |
| min baseline shots = 100 | 2335 | 39 | 36 | -0.032 [-0.048, -0.014] | -0.019 [-0.067, +0.033] |
| min baseline shots = 250 | 2335 | 39 | 36 | -0.032 [-0.048, -0.015] | -0.019 [-0.070, +0.031] |
| min baseline shots = 400 | 1984 | 33 | 30 | -0.028 [-0.046, -0.008] | -0.023 [-0.078, +0.029] |
| venue-matched baseline (team-season-home/away) | 2335 | 39 | 39 | -0.027 [-0.043, -0.009] | -0.009 [-0.062, +0.044] |

## 6. Backtest

| Variant | Games | MAE tilt projection | MAE no-tilt regional | MAE opponent PPS to date | MAE league avg | Tilt - naive MAE [95%] | Shot-mix log-score gain / shot [95%] |
|---|---|---|---|---|---|---|---|
| primary (all prior games) | 31 | 0.120 | 0.119 | 0.119 | 0.130 | +0.001 [-0.009, +0.010] | +0.039 [+0.013, +0.064] |
| same-season prior games only | 29 | 0.114 | 0.113 | 0.115 | 0.128 | -0.001 [-0.012, +0.010] | +0.037 [+0.008, +0.063] |
| min prior Syracuse games = 5 | 34 | 0.123 | 0.123 | 0.123 | 0.132 | -0.000 [-0.010, +0.010] | +0.032 [+0.006, +0.058] |
| min prior Syracuse games = 12 | 27 | 0.120 | 0.120 | 0.120 | 0.127 | -0.001 [-0.011, +0.010] | +0.032 [+0.002, +0.059] |
| min opponent prior FGA = 200 | 31 | 0.120 | 0.119 | 0.119 | 0.130 | +0.001 [-0.008, +0.010] | +0.039 [+0.012, +0.064] |

## 7. Automated tests

40 tests collected. In the pipeline run, 32 unit tests passed and 0 failed (geometry recovery on synthetic courts, leakage controls, chronological blocks, parsing, validation assertions, tilt estimator on planted effects, joint-draw correlation, backtest no-future-information, projection shrinkage). The remaining 8 output-consistency tests (CSV vs results, draw completeness, no stale outputs, README/VALIDATION numbers, PDF contents) run after the docs are built; `run_all.py` fails if any test fails.

## 8. Unsuccessful checks, corrections to earlier versions, and remaining limitations

**Unsuccessful or partial checks**
- **fit stability: hoop_y range across seasons, halves AND months**
- **fit stability: arc radius range across seasons, halves AND months**
- Geometry refits by calendar month are not stable in hoop y / radius individually (see section 3); mitigated, not eliminated.
- 2026-27 contains only 7 Syracuse games; its effect estimates are wide and are reported only as a consistency check.
- The walk-forward backtest cannot show a game-level PPS gain for the tilt projection (it does not beat the opponent's own PPS to date).

**Corrections relative to the first published version of this project**
- Reframed from "zone defense" to *shots against Syracuse*; the data contain no scheme labels.
- Hoop location was previously (25, 2.75) from a variance-minimising fit; the calibrated hoop is (25.00, 1.55). Distances and every region boundary changed.
- 978 FGA with `pointsAttempted` = 0 were silently dropped before (340 of them threes); they are now classified from text.
- Shooter skill previously used all non-Syracuse games, including held-out ones (leakage); it is now fold-safe and chronological validation was added.
- "Paint" was a radial band (5-11 units) and is now the explicitly radial *short non-rim 2* region (4-10 ft); it is not the lane.
- The opponent baseline was per team across seasons and ignored baseline noise; it is now per team-season with a nested bootstrap, and joint tilt draws are used by the reports.
- A parser bug (assist text changed format mid-2025-26) would have reported a 0% assisted rate for 2026-27 teams; fixed and guarded.
- Sample sizes and intervals reported earlier (e.g. a 59.5k-shot baseline) are superseded by the numbers in this report.

**Remaining limitations**
No scheme/lineup/shot-clock/possession context; no turnovers, fouls, free throws or rebounds; small Syracuse sample; ESPN is an unofficial source whose format can change; the geometry fit is weakly identified in some sub-periods.
