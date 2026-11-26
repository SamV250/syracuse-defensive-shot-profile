# Validation report

Generated from `outputs/results.json` by `build_docs.py`. Failed checks are listed, not hidden. Data cutoff **2026-11-26**; snapshot 1,393 games, 217,719 shooting plays, 163,199 FGA.

## 1. Box-score reconciliation (official totals vs play-by-play)

| Metric | Result |
|---|---|
| Team-games reconciled | 2,786 |
| FGA / FGM / 3PA / FTA exact match | 98.64% / 99.17% / 99.03% / 99.46% |
| Total FGA: plays vs official | 163,143 vs 163,732 (plays are 0.36% fewer) |
| Team-games with FGA mismatch | 38 (25 fewer plays than box, 13 more); mean abs difference 21.0 FGA |
| Games excluded (any of FGA, FGM, 3PA, 3PM differs for either team) | 39 of 1,393 |
| Games used | 1,354 |

## 2. Duplicates, missing values, parsing

| Check | Result |
|---|---|
| Duplicate (game, play id) / (game, sequence) rows | 0 / 0 |
| FGA sharing game/period/clock/shooter/text with another play (distinct ids; also identical x,y) | 100 (9); retained, immaterial |
| FGA missing coordinates | 0.00% |
| ESPN `pointsAttempted` = 0 | 978 FGA (340 are threes by text; 2 vs 3 parsed from text when the field is 0) |
| `pointsAttempted` = 3 without three-point wording | 25 (treated as threes) |
| Assisted share of made FG (overall / worst month) | 52.2% / 51.0% (pipeline fails outside 35-80%) |
| Shooter name parse rate | 99.998% |
| Data fingerprint vs frozen snapshot | `da0692769ad18140...` matches `docs/data_manifest.json` |

## 3. Venue coordinate validity (critical finding)

Geometry-free test: share of three-point attempts in the raw corner zone (y <= 5, |x-25| >= 20). Venues (home team) with >= 5 games of >= 10 threes: 190; median 19.9%, 5th percentile 11.9%.
**Flagged (< 5%): venue id 183 (Syracuse's home arena), mean 1.0%**; 21 of its 24 games have zero corner attempts
(28 such games league-wide). At that venue 1.1% of threes are recorded below y=10 (elsewhere 25.2%). Syracuse-faced games with valid coordinates: 15 of 39.
Per-venue table: `outputs/validation/venue_coordinate_check.csv`. The cause (ESPN/stat-crew recording at that arena) is unknown; the gate is empirical. Games at flagged venues stay in every coordinate-free analysis and are excluded from every location analysis.

## 4. Court geometry and shot classification (valid-venue games only)

Fitted geometry: hoop (25.00, 1.90); arc radius 22.10; arc top y = 24.0; rulebook-derived corner line 21.62 (measured 22.0);
scale 0.998 units/ft (arc) vs 1.015 (corner line); baseline y = -3.34. The fit uses stable landmarks (arc top and 45-degree wing edge) after an earlier joint search proved weakly identified.

| Check | Value | Expectation | Result |
|---|---|---|---|
| fit stability: hoop_y range across the two seasons | 0.0000 | <= 0.3 units | PASS |
| fit stability: arc radius range across the two seasons | 0.0000 | <= 0.3 units | PASS |
| fit stability: hoop_y range across seasons, halves AND months | 0.4500 | <= 0.3 units | FAIL |
| fit stability: arc radius range across seasons, halves AND months | 0.4500 | <= 0.3 units | FAIL |
| fit stability: arc TOP (hoop_y + radius) range across all refits | 0.0000 | <= 0.3 units | PASS |
| scale cross-check |arc - corner| (units/ft) | 0.0174 | <= 0.03 | PASS |
| fitted scale vs 1.0 (coordinates ~ feet) | 0.9979 | within 0.9-1.1 | PASS |
| measured corner line vs rulebook-derived corner line (units; integer grid = +/-0.5) | 0.3780 | <= 0.7 | PASS |
| fitted baseline_y vs min observed y | -3.3391 | min y within 2 units of baseline | PASS |
| two/three label agrees with fitted line (all FGA) | 0.9975 | >= 0.98 | PASS |
| labelled 3PA inside fitted line | 0.0063 | <= 0.02 | PASS |
| labelled 2PA beyond fitted line | 0.0000 | <= 0.005 | PASS |
| label agreement, line fitted on 2025-26 applied to 2026-27 | 0.9975 | >= 0.98 | PASS |
| dunks beyond 6 ft | 0.0093 | <= 0.05 | PASS |
| tip shots beyond 6 ft | 0.0000 | <= 0.05 | PASS |
| layups beyond 10 ft | 0.0017 | <= 0.03 | PASS |
| jump shots inside 2 ft | 0.0040 | <= 0.03 | PASS |
| median made-dunk location vs fitted hoop (ft) | 0.1002 | <= 1.5 ft | PASS |
| FGA beyond fitted baseline (y < baseline - 0.5) | 0.0002 | <= 0.005 | PASS |
| FGA at x boundary (0 or 50) | 0.0005 | <= 0.002 | PASS |
| FGA at y==0 (integer-grid bin, not clamping) | 0.0363 | informational | PASS |
| FGA excluded as backcourt (y >= 47) or no shooter | 53 | informational | PASS |
| every region has >= 3% of FGA | 0.0874 | >= 0.03 | PASS |
| max change in any region tilt under perturbed geometry | 0.0853 | <= 0.10 | PASS |

**The 2 failed check(s):**
- **fit stability: hoop_y range across seasons, halves AND months** (value 0.450; expected <= 0.3 units)
- **fit stability: arc radius range across seasons, halves AND months** (value 0.450; expected <= 0.3 units)

*Diagnosis.* Each landmark is stable month to month (arc top 24.0, corner line 22.0, median made-dunk y = 2, wing-edge distance 22.3-22.5), so the coordinate frame does **not** drift. By season and by half-season the fit is identical. Only the monthly refits of hoop_y/radius
differ (2025-11: hoop_y 1.50, R 22.50 (n=33,988), 2025-12: hoop_y 1.95, R 22.05 (n=23,626), 2026-01: hoop_y 1.90, R 22.10 (n=29,768), 2026-02: hoop_y 1.95, R 22.05 (n=26,553), 2026-11: hoop_y 1.90, R 22.10 (n=30,904)) because the wing-edge root is shallow (hoop_y and radius trade off along hoop_y + radius = 24.0). Excluding the artifact venue did not change this. **Impact:** region tilts move by at most 0.085 when the geometry is perturbed by +/-0.55 units
or scale 0.97/1.05; headline results use no coordinates. Classification agreement is 99.75% (in-sample; the line is fitted on those labels) and 99.75% out-of-sample (fit 2025-26, applied 2026-27).
The lane and free-throw line drawn on report courts use nominal NCAA dimensions at the fitted scale and are not independently validated.

## 5. Shot-quality model validation (valid-venue games, opponents' shots against non-Syracuse defenses)

| Validation | Model | Test FGA | Log loss | Brier | AUC |
|---|---|---|---|---|---|
| 5-fold CV grouped by game | constant | 155360 | 0.6865 | 0.2467 | 0.500 |
| 5-fold CV grouped by game | location | 155360 | 0.6423 | 0.2258 | 0.647 |
| 5-fold CV grouped by game | location+shooter | 155360 | 0.6419 | 0.2256 | 0.648 |
| Forward-chaining (earlier days only) | constant | 122745 | 0.6871 | 0.2470 | 0.500 |
| Forward-chaining (earlier days only) | location | 122745 | 0.6440 | 0.2266 | 0.644 |
| Forward-chaining (earlier days only) | location+shooter | 122745 | 0.6441 | 0.2266 | 0.644 |
| Train 2025-26, test 2026-27 | constant | 30782 | 0.6852 | 0.2460 | 0.500 |
| Train 2025-26, test 2026-27 | location | 30782 | 0.6394 | 0.2244 | 0.653 |
| Train 2025-26, test 2026-27 | location+shooter | 30782 | 0.6393 | 0.2243 | 0.654 |

Leakage controls (each has a regression test): shooter skill from training rows only; **geometry refitted on each training split**; constant baselines from the training split only; chronological blocks cut on calendar days with `train.day.max() < test.day.min()`.
Geometry refit vs one global fit changes chronological log loss by +0.0000. Max calibration gap across deciles (chronological): 0.016. Shooter skill adds -0.0001 log loss chronologically.

## 6. Opponent-adjusted analysis and sensitivity (coordinate-free categories)

| Specification | Syracuse FGA | Games | Team-seasons | 3-pt share (x) | Points/shot vs own norm | 2-pt jumper: actual - expected |
|---|---|---|---|---|---|---|
| main (team-season, all seasons) | 2335 | 39 | 36 | 0.89 [0.84, 0.94] | -0.050 [-0.106, +0.009] | -0.149 [-0.237, -0.063] |
| season 2025-26 only | 1915 | 32 | 29 | 0.89 [0.84, 0.95] | -0.042 [-0.101, +0.018] | -0.138 [-0.236, -0.038] |
| season 2026-27 only | 420 | 7 | 7 | 0.89 [0.76, 1.01] | -0.086 [-0.226, +0.075] | -0.199 [-0.356, -0.075] |
| min baseline shots = 50 | 2335 | 39 | 36 | 0.89 [0.84, 0.94] | -0.050 [-0.104, +0.007] | -0.149 [-0.234, -0.057] |
| min baseline shots = 100 | 2335 | 39 | 36 | 0.89 [0.84, 0.94] | -0.050 [-0.103, +0.008] | -0.149 [-0.233, -0.057] |
| min baseline shots = 250 | 2335 | 39 | 36 | 0.89 [0.84, 0.94] | -0.050 [-0.105, +0.007] | -0.149 [-0.236, -0.064] |
| min baseline shots = 400 | 1984 | 33 | 30 | 0.90 [0.84, 0.95] | -0.050 [-0.114, +0.008] | -0.131 [-0.228, -0.029] |
| venue-matched baseline (team-season-home/away) | 2335 | 39 | 39 | 0.89 [0.84, 0.95] | -0.035 [-0.092, +0.021] | -0.145 [-0.233, -0.055] |
| opponent clusters: resample whole opponent team-seasons | 2335 | 39 | 36 | 0.89 [0.84, 0.94] | -0.050 [-0.106, +0.007] | -0.149 [-0.242, -0.054] |
| opponent AT Syracuse only (vs their own away games) | 1403 | 24 | 24 | 0.89 [0.83, 0.96] | -0.040 [-0.120, +0.042] | -0.122 [-0.223, -0.017] |
| opponent HOSTING Syracuse only (vs their own home games) | 932 | 15 | 15 | 0.89 [0.81, 0.99] | -0.028 [-0.100, +0.054] | -0.181 [-0.344, -0.022] |
| garbage time excluded (both sides) | 2186 | 39 | 36 | 0.89 [0.84, 0.95] | -0.053 [-0.107, 0.000] | -0.156 [-0.247, -0.064] |

| Shot type | Share vs Syracuse | Share vs same teams elsewhere | Relative frequency (x) [95% CI] | Actual - expected pts/attempt [95% CI] | Holm p | Syracuse FGA |
|---|---|---|---|---|---|---|
| Three-point attempt | 36.2% | 40.1% | 0.89 [0.84, 0.94] | -0.010 [-0.117, +0.103] | 1.000 | 846 |
| Layup / dunk / tip | 39.9% | 37.8% | 1.05 [0.98, 1.12] | -0.022 [-0.099, +0.052] | 1.000 | 932 |
| Two-point jump shot | 23.9% | 22.1% | 1.12 [1.02, 1.22] | -0.149 [-0.237, -0.063] | 0.006 | 557 |

Relative frequency = share vs Syracuse / the same team-seasons' share against other defenses (x); a team at 40% threes with 0.89x is at about 36% (a 4-point change). Expected points per category use the league average of that category (no coordinates). Bootstrap: Syracuse games and each baseline team-season's games are
resampled (shots within a game stay together); the opponent-cluster row resamples whole opponent team-seasons; joint draws are saved in `outputs/adjusted_category_draws.csv`.

**Placebo (identical analysis, each other ACC defense as the treated defense).** Syracuse's three-point relative frequency 0.89x ranks 2 of 18 (others 0.81-1.13, median 1.01);
two-point jump-shot actual-minus-expected -0.149 ranks 1 of 18 (others median -0.031, sd 0.038);
actual points/shot vs own norm -0.050 ranks 6 (others median -0.028, sd 0.051). `outputs/placebo_acc_defenses.csv`.

## 7. Location analysis (exploratory; valid-venue games only)

15 Syracuse-faced games, 932 attempts. Shot-quality-model expected points (selection) +0.001 [-0.024, +0.027].

| Region | Share vs Syracuse (away games) | Share elsewhere | Relative frequency (x) [95% CI] | Syracuse FGA |
|---|---|---|---|---|
| Rim (<=4 ft) | 33.9% | 31.3% | 1.05 [0.91, 1.19] | 316 |
| Short non-rim 2 (4-10 ft) | 18.9% | 17.2% | 1.14 [0.93, 1.40] | 176 |
| Long 2 (>10 ft) | 10.2% | 11.4% | 1.04 [0.81, 1.31] | 95 |
| Corner 3 | 7.9% | 8.7% | 0.80 [0.61, 1.01] | 74 |
| Above-break 3 | 29.1% | 31.4% | 0.92 [0.82, 1.05] | 271 |

Nothing here is distinguishable from no change; the sample is too small for region-level conclusions.

## 8. Walk-forward backtest (category projection)

| Variant | Games | Miss: tilt projection | Miss: no-tilt mix | Miss: opponent's own record | Miss: league avg | Projection - own record [95%] | Shot-mix log-score gain / shot [95%] |
|---|---|---|---|---|---|---|---|
| primary: same-season prior games | 29 | 0.113 | 0.114 | 0.115 | 0.128 | -0.002 [-0.004, +0.002] | +0.0033 [-0.0016, +0.0081] |
| pooled prior seasons | 31 | 0.119 | 0.119 | 0.119 | 0.130 | 0.000 [-0.002, +0.002] | +0.0025 [-0.0022, +0.0070] |
| primary, min prior Syracuse games = 5 | 32 | 0.118 | 0.118 | 0.120 | 0.130 | -0.002 [-0.005, +0.002] | +0.0034 [-0.0012, +0.0077] |
| primary, min prior Syracuse games = 12 | 25 | 0.113 | 0.114 | 0.116 | 0.124 | -0.002 [-0.005, +0.001] | +0.0041 [-0.0014, +0.0092] |
| primary, min opponent prior FGA = 200 | 26 | 0.116 | 0.116 | 0.116 | 0.138 | 0.000 [-0.002, +0.003] | +0.0032 [-0.0019, +0.0083] |

Primary = same-season prior games (rosters turn over; this is also how `report.py` treats the live opponent). Pooled seasons shown for comparison; conclusions are identical. "Miss" = mean absolute error in points per field-goal attempt per game.

## 9. Independent re-computation

`verify_independent.py` recomputes counts, shares, tilts, the selection/making/points decomposition, season and sensitivity estimates, a separate bootstrap (2000 draws, different seed), the walk-forward backtest and PDF contents with separately written code that imports no analysis module:
**52 of 52 checks match** (no failures). Not independently re-implemented: gradient-boosted model metrics (log loss, Brier, AUC); geometry fit.

## 10. Automated tests

59 tests collected. In the pipeline run, 46 unit tests passed and 0 failed (geometry recovery on synthetic courts, leakage controls, strict chronological blocks, per-fold geometry refit, fold-only baselines, venue gate, parsing, validation assertions, tilt estimator on planted effects, joint-draw correlation, cluster bootstrap, backtest no-future-information incl. same-day). The remaining 13 output-consistency tests (CSV vs JSON, draws, no stale outputs, README/VALIDATION numbers, previews rendered from the final PDFs, links, no local paths) run after the docs are built; `run_all.py` fails if any test fails.

## 11. Unsuccessful checks and remaining limitations

**Unsuccessful**
- **fit stability: hoop_y range across seasons, halves AND months** (value 0.450; expected <= 0.3 units)
- **fit stability: arc radius range across seasons, halves AND months** (value 0.450; expected <= 0.3 units)
- Monthly refits of hoop_y/radius are not stable to 0.3 units (see section 4); mitigated, not eliminated; affects only the exploratory location tier.
- The scouting projection could not be shown to beat the opponent's own record on game scoring or shot mix (29 games).
- Location effects against Syracuse are untestable beyond 15 away games.

**Remaining limitations:** no scheme/lineup/shot-clock/defender/transition data; field-goal attempts only; 39 Syracuse games; ESPN is an unofficial source whose format and history can change; the venue gate is empirical, not explained.
