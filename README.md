# Syracuse Defensive Shot Profile & Opponent Scouting

Independent, reproducible analysis of how opponents' shots differ when they play Syracuse, plus a two-page opponent scouting report generator.
Built from public ESPN play-by-play (data through **2026-11-26**). Not affiliated with or endorsed by Syracuse University or ESPN.

> **Scope note.** The data contain no defensive-scheme labels. Everything below describes *shots taken against Syracuse*; it does **not**
> establish that those possessions were zone possessions, and it makes no claim about why the shot profile differs.

## Executive summary

- **Shot selection differs, and it survives the controls.** Compared with *the same team in the same season* against other defenses, opponents' shots against
  Syracuse are worth **0.032 points/shot less** by location (effect -0.032, 95% CI [-0.049, -0.014], 2335 FGA, 39 games). The sign is negative in both seasons
  (-0.024 in 2025-26 with 32 games; -0.068 in 2026-27, a larger estimate that rests on only 7 games) and in every sensitivity specification
  (range -0.068 to -0.024).
- **The mix shift is concentrated in two regions.** Corner threes are 0.37x as common (95% CI 0.22-0.54); short non-rim twos (4-10 ft) are
  1.45x as common (1.28-1.64).
- **No detectable shot-making difference overall:** -0.019 points/shot [-0.069, +0.032] (includes 0).
  One exploratory regional signal (Short non-rim 2 (4-10 ft): -0.101 pts/shot, Holm-adjusted p = 0.047) was one of five regions tested and is treated as a lead for film, not a finding.
- **The scouting projection forecasts shot mix, not game points.** Walk-forward over 31 Syracuse games using only earlier information, the tilt improves the
  shot-mix forecast (+0.039 log-score/shot, [+0.013, +0.064]) but does **not** beat the opponent's own PPS-to-date at predicting game PPS
  (MAE difference +0.001, [-0.009, +0.010]). Treat projected-PPS changes as directional.
- **Data quality is documented, not assumed:** 98.6% of team-games reconcile exactly to official box-score FGA; 39 games that do not are excluded.
  Court geometry is calibrated from the data (scale 1.016 units/ft); 2 of 24 geometry checks failed and are explained in [docs/VALIDATION.md](docs/VALIDATION.md).

## Scouting report previews

- **Duke Blue Devils**: 7 games, 411 FGA; regional-efficiency PPS 1.046 -> projected 1.019 (-0.027, 95% interval [-0.059, -0.005], excludes 0)
- **Oklahoma Sooners**: 7 games, 407 FGA; regional-efficiency PPS 1.056 -> projected 1.023 (-0.032, 95% interval [-0.070, +0.007], includes 0)

![scouting_duke](docs/previews/scouting_duke_p1.png)
![scouting_duke](docs/previews/scouting_duke_p2.png)
![scouting_oklahoma](docs/previews/scouting_oklahoma_p1.png)
![scouting_oklahoma](docs/previews/scouting_oklahoma_p2.png)

Page 1 is the regional-efficiency projection with the shot chart on the calibrated court and data-derived observations; page 2 is the separate model-based shot quality, the backtest evidence,
film-review questions and similar past Syracuse opponents. PDFs: `outputs/scouting_*.pdf`.

## Verified findings (all numbers generated from `outputs/results.json`)

### Opponent-adjusted effects and robustness (team-season control, nested bootstrap, 3000 draws)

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

### Region tilt and exploratory region-level shot making

| Region | Share vs Syracuse | Share vs other defenses | Tilt (same teams, same season) [95% CI] | Making effect (pts/shot) [95% CI] | Holm p (making) | Syracuse FGA |
|---|---|---|---|---|---|---|
| Rim (<=4 ft) | 30.6% | 32.8% | 0.92x [0.83, 1.01] | +0.043 [-0.035, +0.118] | 0.864 | 714 |
| Short non-rim 2 (4-10 ft) | 22.1% | 15.8% | 1.45x [1.28, 1.64] | -0.101 [-0.180, -0.023] | 0.047 | 517 |
| Long 2 (>10 ft) | 11.0% | 11.3% | 1.02x [0.87, 1.21] | -0.117 [-0.244, +0.017] | 0.371 | 258 |
| Corner 3 | 3.5% | 8.7% | 0.37x [0.22, 0.54] | -0.003 [-0.282, +0.268] | 1.000 | 81 |
| Above-break 3 | 32.8% | 31.4% | 1.04x [0.97, 1.12] | +0.015 [-0.098, +0.134] | 1.000 | 765 |

Tilt = share of Syracuse-faced FGA in a region / the same team-seasons' share against other defenses, weighted by shots taken against Syracuse. Region-level making effects are exploratory (5 comparisons, Holm-adjusted).

### Shot-quality model validation (opponents' shots against non-Syracuse defenses only)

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

Held-out performance is similar under random-grouped, chronological and cross-season validation (log loss gain over constant, chronological: 0.0431). Shooter skill, now computed from training folds only,
adds +0.0002 log loss in chronological validation, i.e. essentially nothing; location and shot type carry the model. Max calibration gap across deciles (chronological): 0.015.

### Backtest of the scouting projection

| Variant | Games | MAE tilt projection | MAE no-tilt regional | MAE opponent PPS to date | MAE league avg | Tilt - naive MAE [95%] | Shot-mix log-score gain / shot [95%] |
|---|---|---|---|---|---|---|---|
| primary (all prior games) | 31 | 0.120 | 0.119 | 0.119 | 0.130 | +0.001 [-0.009, +0.010] | +0.039 [+0.013, +0.064] |
| same-season prior games only | 29 | 0.114 | 0.113 | 0.115 | 0.128 | -0.001 [-0.012, +0.010] | +0.037 [+0.008, +0.063] |
| min prior Syracuse games = 5 | 34 | 0.123 | 0.123 | 0.123 | 0.132 | -0.000 [-0.010, +0.010] | +0.032 [+0.006, +0.058] |
| min prior Syracuse games = 12 | 27 | 0.120 | 0.120 | 0.120 | 0.127 | -0.001 [-0.011, +0.010] | +0.032 [+0.002, +0.059] |
| min opponent prior FGA = 200 | 31 | 0.120 | 0.119 | 0.119 | 0.130 | +0.001 [-0.008, +0.010] | +0.039 [+0.012, +0.064] |

Methods and hyper-parameters were fixed in `config.py` before the backtest; the table shows sensitivity, not tuning.

## Methodology

1. **Ingest** (`ingest.py`): ESPN game summaries for the ACC, every team that has Syracuse on its schedule, and all of those teams' games dated on or before 2026-11-26. Every shooting play keeps its ESPN play id.
2. **Validate** (`validate_data.py`, `validate_geometry.py`): schema/duplicate/date assertions; reconciliation of play-derived FGA, FGM, 3PA, 3PM, FTA, FTM to box scores per team-game; games that fail are excluded; coordinate coverage; parser-regression guards.
3. **Geometry** (`geometry.py`): hoop centre, three-point arc and corner line are *fitted* from the data (not assumed to be feet); regions are defined by calibrated distance and the fitted corner/arc break:
   rim (<= 4 ft), short non-rim 2 (4-10 ft, radial band - **not** the lane), long 2 (> 10 ft), corner 3, above-break 3.
4. **Shot model** (`model.py`): gradient-boosted P(make) on location, type, period and shrunk shooter skill. Skill is computed from training observations only (leave-own-game-out within training; training-only totals for held-out rows). Validated randomly, chronologically and across seasons.
5. **Adjusted effects** (`adjusted.py`): paired comparison against each opponent's own team-season record elsewhere; out-of-fold predictions; nested bootstrap over Syracuse games and baseline games; complete joint draws saved to `outputs/adjusted_tilt_draws.csv`.
6. **Scouting projection** (`scouting.py`, `report.py`): regional shrunk PPS re-weighted by the tilt; uncertainty pairs each complete joint tilt draw with an opponent-game resample. This is **not** the expected-points model, which is reported separately.
7. **Backtest** (`backtest.py`): walk-forward, strictly pre-game information, against naive baselines.

## Limitations

- No scheme labels: results are about shots against Syracuse, not zone possessions or any coverage.
- 39 Syracuse games; the 2026-27 season has only 7. Single-opponent reports have wide intervals and an opponent's projected PPS change usually includes 0.
- Shot quality only: turnovers, fouls, free throws, rebounds, tempo and lineups are not modelled. Lineup and shot-clock context are absent from the feed.
- Team-season baselines assume an opponent plays similarly against Syracuse and others apart from the defense; opponent quality is controlled for offense identity, not for in-game context (score, foul trouble).
- ESPN coordinates are integer-gridded and the geometry fit is only weakly identified in some sub-periods (see validation); impact on tilts is bounded in the geometry perturbation test.
- Public ESPN endpoints are unofficial and can change. Play-text parsing (assists, three-point flags) has already been corrected once; guards now fail loudly if the feed changes.

## Reproduce

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt            # add requirements-dev.txt for tests and PDF previews
python3 run_all.py                         # ingest -> validate -> model -> adjusted -> backtest -> reports -> docs -> tests
python3 run_all.py --skip-ingest           # reuse data/processed/ (no network)
python3 report.py <espn_team_id>           # a single new report, e.g. 150 = Duke
python3 -m pytest tests                    # unit tests (+ output-consistency tests after a pipeline run)
```

Raw ESPN data are not committed (size, and they come from unofficial endpoints); `data/` is rebuilt by `ingest.py`. See [docs/SCHEMA.md](docs/SCHEMA.md) for table definitions and [docs/VALIDATION.md](docs/VALIDATION.md) for every check performed, results, failures and remaining limitations.

Dataset snapshot: 1,393 games (2025-11-03 to 2026-11-26), 163,199 field-goal attempts, 1,354 usable games after box-score reconciliation.
