# Syracuse Defensive Shot Profile & Opponent Scouting

*Independent analysis of public ESPN play-by-play through **2026-11-26**. Not affiliated with Syracuse University or ESPN. All points are per field-goal attempt, not per possession.*

[![Oklahoma scouting report, page 1](docs/previews/scouting_oklahoma_p1.png)](outputs/scouting_oklahoma.pdf)

**More examples:** - **Duke Blue Devils**: [PDF](outputs/scouting_duke.pdf), preview [page 1](docs/previews/scouting_duke_p1.png) / [page 2](docs/previews/scouting_duke_p2.png) · - **Oklahoma Sooners**: [PDF](outputs/scouting_oklahoma.pdf), preview [page 1](docs/previews/scouting_oklahoma_p1.png) / [page 2](docs/previews/scouting_oklahoma_p2.png) · [all numbers and checks](docs/VALIDATION.md) · [release audit](docs/RELEASE_AUDIT.md)

## The problem and why it matters

Before a game, a scouting staff wants to know how an opponent's shot mix is likely to change against *this* defense, and what to look for on film.
This project compares each opponent with **itself** (same team, same season) in its games against other defenses, then turns the historical pattern against Syracuse into a two-page, coach-readable
report for any upcoming opponent: what they usually do, how Syracuse opponents' shot mix has shifted, how sure we are, and which film questions follow.

## What the data show (verified; 52/52 independent re-computations match)

| Finding | Estimate | How sure |
|---|---|---|
| Opponents take fewer threes against Syracuse | **0.89x** their usual three-point share (CI 0.84-0.94); 36.2% of attempts vs 40.1%, i.e. about 4 percentage points | **Supported**: same in both seasons, at home and away, with opponent clustering and garbage time removed. Among the lowest of 18 ACC defenses (rank 2) |
| Opponents' two-point jump shots go in less often than expected | **-0.149 points per attempt** ([-0.237, -0.063]), about 7 percentage points of FG% | **Supported**: negative in every specification; lowest of 18 ACC defenses (others: median -0.031); Holm p = 0.006 |
| All shots: actual points per attempt vs the team's own norm | -0.050 ([-0.106, +0.009]) | **Suggestive only**: CI includes 0; other ACC defenses average -0.028, so not distinguishable from facing any ACC defense |
| Points expected from the shot *mix* alone | -0.002 ([-0.011, +0.006]) | Fewer threes are replaced by two-point jumpers and close shots; the swap is worth about zero |

**Not claimed:** that these possessions were zone possessions (the data have no scheme labels), that Syracuse's defense *caused* the differences (association only), anything about turnovers, free throws, rebounds or possessions.

## A data problem found and fixed in the audit

At **one venue of 190, Syracuse's home arena, ESPN's shot coordinates are not comparable** to every other venue: 1.0% of three-point attempts fall in the corner zone vs a venue median of 19.9%
(21 of its 24 games have no corner attempt at all; 1.1% of its threes are recorded below y=10 vs 25.2% elsewhere).
An earlier version of this project reported large corner-three and short-two "effects" and a significant shot-mix backtest gain; those were artifacts of this recording problem and have been **removed**. Headline results now use shot *categories*
(three / layup-dunk-tip / two-point jump shot) that need no coordinates; location analysis is restricted to venues passing the validity gate (only the 15 games Syracuse played away) and shows nothing detectable
(exploratory; 932 attempts). Details and before/after: [docs/RELEASE_AUDIT.md](docs/RELEASE_AUDIT.md).

## The scouting deliverable and how well it forecasts

`python3 report.py <ESPN team id>` writes a two-page PDF: plain-English bottom line, shot chart, normal vs projected shot mix with 95% intervals, a *supported / suggestive / not established* table, observations, film-review questions,
and similar past Syracuse opponents to pull film on. Walk-forward backtest over 29 Syracuse games using only earlier information: the projection's average miss in points per shot is
0.113 vs 0.115 for the opponent's own record
(difference -0.002, [-0.004, +0.002]), and its shot-mix forecast gains +0.0033 log-score per shot ([-0.0016, +0.0081]).
**Neither is distinguishable from zero**: the tilt is small and 29 games cannot show a benefit. Predicting the shot mix and predicting scoring efficiency are different tasks; this is a framework for film review, not a validated forecast.

## Limitations (what constrains vs what would invalidate)

- **Constrain the interpretation:** 39 Syracuse games (only 7 from 2026-27); association not causation; field-goal attempts only; no lineup, shot-clock, defender, transition or scheme data; baselines compare against opponents' other games, which differ in opposition quality (the ACC placebo bounds this).
- **Would have invalidated the first version (now handled):** non-comparable coordinates at Syracuse's arena; geometry fitted on future data; leakage via shooter skill; same-day information in validation.
- **Remaining checks that fail** (2 of 24 geometry checks; see [VALIDATION.md](docs/VALIDATION.md)): month-to-month stability of the fitted hoop/arc parameters. They affect only the exploratory location tier.

## Reproduce

```bash
python3 -m venv .venv && source .venv/bin/activate        # tested with Python 3.13 (macOS)
pip install -r requirements-dev.txt
python3 run_all.py                       # ingest -> validate -> model -> adjusted -> backtest -> reports -> verify -> docs -> tests
python3 run_all.py --skip-ingest         # reuse data/processed/ without network access
python3 report.py 201                    # one report (ESPN team id; 201 = Oklahoma)
```

**Frozen data vs live refresh.** `ingest.py` pulls ESPN's unofficial public endpoints and keeps only games dated on or before 2026-11-26. `docs/data_manifest.json` stores a SHA-256 fingerprint of the frozen snapshot;
`validate_data.py` reports whether the data you downloaded match it (currently: match). If ESPN revises history, a live refresh may not reproduce these numbers exactly: that is a data change, not a code change.

Repository map: `ingest.py` (download/parse) · `validate_data.py`, `validate_geometry.py` (checks, venue gate) · `features.py`, `geometry.py` · `model.py` (shot-quality model) · `adjusted.py` (paired analysis, bootstrap, placebo) ·
`scouting.py`, `backtest.py`, `report.py` · `verify_independent.py` (separate re-computation) · `tests/` · `docs/` (SCHEMA, VALIDATION, RELEASE_AUDIT, previews) · `outputs/` (CSV/JSON/PDF).

Dataset snapshot: 1,393 games (2025-11-03 to 2026-11-26), 163,199 field-goal attempts, 1,354 games usable after box-score reconciliation.
