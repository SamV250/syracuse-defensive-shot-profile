# Syracuse zone-defense scouting model

Goal: expected-points-per-shot model for shots against Syracuse's 2-3 zone, plus a one-page
opponent "zone vulnerability" report.

## Data
`python3 fetch_data.py` pulls completed Syracuse games from ESPN's public API (raw JSON cached
in `data/raw/`) and writes `data/shots.parquet`.

## Data audit (2023-2027 seasons, 21,246 shot-type plays)
- Shot (x, y) coordinates are **only reliably present for 2025-26 (99.5%) and 2026-27 (100%)**.
  Earlier seasons are 22-34% populated, so they are unusable for location modelling.
- Usable: ~39 games, ~6,200 shots, ~3,100 of them opponent shots against the zone.
- Missing coordinates are sometimes a sentinel (~ -214748340); filter `x > -1000`.
- `shootingPlay` includes free throws; filter on `type` / `pts_att` before modelling.
- Court coordinate orientation still needs to be verified (x spans 1-50, y spans -4 to 85).

## League baseline (`python3 fetch_acc.py` -> `data/shots_acc.parquet`)
- 18 ACC teams (ESPN ids in `fetch_acc.py`), 2025-26 and 2026-27: 534 unique games, 85,387
  shot-type plays, 99.8% with coordinates. Includes games vs. 213 non-ACC opponents.
- Each row has `team_id` (shooter's team) and `def_team_id`, so "shots against Syracuse" is
  `def_team_id == "183"`.
- Raw, unadjusted first look (FGA only): vs Syracuse 3PA rate 36.2% vs 41.8% elsewhere, FG%
  44.0% vs 44.3%, points/shot 1.004 vs 1.027 (n=2,278 vs 60,613). Not adjusted for opponent
  quality or shot location; do not quote as a finding.

## Model (`python3 model.py`)
HistGradientBoosting P(make) from shot location/type/period + leave-one-game-out shrunk shooter
skill, trained only on shots vs non-Syracuse defenses (originally 59.5k FGA; 130k after fetch_extra.py). Hoop fitted at (25, 2.75).
- Held-out games (5-fold grouped by game): log loss 0.640 vs 0.687 constant, AUC 0.651;
  calibration within ~1 pt per decile. Shooter skill adds little beyond location.
- Syracuse defense, 2,258 FGA over 38 games (2025-26 and 2026-27):
  - Shot-making effect: +0.004 pts/shot (95% CI -0.047, +0.053) -> no detectable effect.
  - Shot-selection effect: -0.026 pts/shot (95% CI -0.045, -0.006): opponents' shot *mix* is
    worth less. Corner 3s are 3.4% of FGA vs 9.1% elsewhere; paint (non-rim 2s) 17.1% vs 12.6%.
  - Lead (not confirmed, 5 regions tested): paint FG% 32.2% vs 39.3% model-expected (n=385).
- Caveats: opponent offensive strength is not controlled; bootstrap resamples games; free-throw
  trips, fouls drawn and turnovers are not modelled, so this is shot quality only.

## Open problems
1. No zone/man label in the data. Because Syracuse plays zone nearly always, shots against
   Syracuse are treated as "vs zone" and compared with a league baseline (done, see below).
2. Small sample (38 Syracuse games): intervals are wide, especially for single-opponent reports.
3. Only shot quality is modelled: no turnovers, fouls, free throws or rebounds.

## Opponent report (`python3 report.py <espn_team_id> [season]`)
One-page PDF in `outputs/zone_report_<team>.pdf`: opponent shot chart, normal vs zone-projected
shot mix, projected points/shot with a 95% bootstrap interval, and auto-generated talking points.
Projection changes only shot *mix* (Syracuse tilt per region x opponent's shrunk PPS), because
the shot-making effect vs Syracuse was not detectable. Upcoming ESPN ids: Oklahoma 201 (Dec 2),
Duke 150, Florida State 52, Miami 2390, Louisville 97, North Carolina 153.
Early-season samples (7 games) give wide intervals; both example reports' intervals include 0.

## Opponent-adjusted analysis (`python3 fetch_extra.py`, then `python3 adjusted.py`)
`fetch_extra.py` pulls full schedules for every team that faced Syracuse (+37k shots; baseline now
130k FGA). `adjusted.py` compares each opponent with ITSELF against other defenses (paired,
weighted by shots taken vs Syracuse; bootstrap over Syracuse games, team baselines held fixed):
- Shot-selection effect: -0.032 pts/shot (95% CI -0.047, -0.016) -> survives opponent control.
- Shot-making effect: -0.020 pts/shot (95% CI -0.068, +0.030) -> still not detectable.
- Adjusted tilt vs the same teams elsewhere: corner 3 0.38x (CI 0.22-0.55), paint 1.42x
  (1.28-1.56), midrange 0.84x, rim and above-break 3 ~1.0x.
`report.py` now uses these adjusted tilts (run `adjusted.py` first). Re-run model.py numbers on
the larger baseline: selection -0.022 (CI -0.040, -0.002), making -0.004 (CI -0.057, +0.045).
Caveats: still excludes turnovers/fouls/FTs/rebounds; only two seasons of coordinates exist.

## Reproduce
Data are not committed (public ESPN API responses, ~0.5 GB cached). Run in order:
```
pip install pandas pyarrow requests scikit-learn matplotlib reportlab
python3 fetch_data.py        # Syracuse games -> data/shots.parquet
python3 fetch_acc.py         # 18 ACC teams, 2025-26 and 2026-27 -> data/shots_acc.parquet
python3 fetch_extra.py       # every team that faced Syracuse -> data/shots_extra.parquet
python3 model.py             # shot-quality model + unadjusted zone effect
python3 adjusted.py          # opponent-adjusted (paired) effects -> outputs/adjusted_*.csv
python3 report.py 201        # one-page PDF for an ESPN team id (201 = Oklahoma)
```
Data come from ESPN's unofficial public endpoints and may change or disappear. Independent
project, not affiliated with or endorsed by Syracuse University or ESPN.
