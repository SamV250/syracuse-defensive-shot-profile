# Data schema

All tables are rebuilt by `python3 ingest.py` (not committed). Source: ESPN public site API
(`site.api.espn.com/apis/site/v2/sports/basketball/mens-college-basketball`), game summaries with play-by-play and box scores.
Dataset cutoff: `config.DATA_CUTOFF` (games dated on or before that UTC day). Seasons: ending-year convention (2026 = 2025-26).

## `data/processed/shots.parquet` - one row per shooting play (field goals and free throws)

| Column | Type | Meaning |
|---|---|---|
| game_id | str | ESPN event id |
| play_id, seq | str | ESPN play id / sequence number; (game_id, play_id) is unique (asserted) |
| date | datetime (UTC) | game start |
| season | int | ending year |
| team_id | str | shooting team |
| def_team_id | str | defending team (the other team in the game) |
| is_home | bool | shooting team is the home team |
| shooter_id, shooter_name | str | first participant; name parsed from play text |
| period | int | 1-2 halves, 3+ overtimes |
| clock | str | game clock |
| type | str | JumpShot, LayUpShot, DunkShot, TipShot (field goals); MadeFreeThrow (all free throws, made or missed) |
| text | str | ESPN play description |
| made | bool | scoringPlay |
| points_attempted_raw | float | ESPN `pointsAttempted` (0 for ~0.7% of FGA; not trusted for 2 vs 3) |
| is3 | bool | three-point attempt: `pointsAttempted == 3` or three-point wording in `text` |
| assisted | bool | text contains "Assisted by" or "(X assists)" |
| home_score, away_score | float | score AFTER the play (used only for the garbage-time sensitivity) |
| x, y | float | ESPN half-court coordinates; NaN where missing/sentinel. x: 0-50 across the court; y: from near the baseline outward. Units ~ feet (fitted scale in `outputs/geometry.json`) |

## `data/processed/games.parquet` - one row per game

game_id, date, season, n_plays, home_id, away_id, team_ids (comma-separated), and for each team id `T`:
`box_fgm_T, box_fga_T, box_tpm_T, box_tpa_T, box_ftm_T, box_fta_T` (official box-score totals used for reconciliation).

## Analysis table (`features.load_analysis`)

Field goals from *usable* games (box-score reconciled, coordinates >= 95%) with y < 47 and a shooter id, plus:
`xy_valid` (the game's venue passes the coordinate-validity gate; location columns below are NaN where False),
`dist_ft, angle, xc_ft, corner3, region` (calibrated geometry; region in rim, short_two, long_two, corner3, above_break3),
`cat` (coordinate-free: three, close_type = layup/dunk/tip, jumper2 = two-point jump shot), `is3_i, pts_att` (3 if is3 else 2), `made_i, pts`,
`type_code, vs_syr` (defended by Syracuse), `team_season`, `day` (US/Eastern tip-off date), `margin` (shooter margin before the shot),
`secs_left`, `garbage` (pre-specified garbage-time flag).

## Outputs (`outputs/`)

| File | Content |
|---|---|
| results.json | every reported number (single source for README / VALIDATION.md) |
| geometry.json | fitted court geometry |
| validation/*.csv | box-score reconciliation, per-game usability, venue coordinate check, geometry checks, independent verification |
| model_metrics.csv, calibration_*.csv | shot-model validation (grouped CV, chronological, season split) |
| adjusted_effects.csv | headline (coordinate-free) main + sensitivity specifications (effects, 95% CIs) |
| adjusted_tilt.csv | category shares, relative frequencies, category-level making effects, Holm p-values |
| adjusted_category_draws.csv | complete joint bootstrap draws (selection, making, ppa, three tilts, three category-making effects) |
| placebo_acc_defenses.csv | identical analysis with each other ACC defense as the treated defense |
| location_exploratory_*.csv | location-based (valid-venue games only) exploratory results |
| backtest_games.csv, backtest_summary.csv | walk-forward backtest, per-game and summary |
| scouting_<team>.pdf | two-page opponent reports |
