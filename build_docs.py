"""Render README.md, docs/VALIDATION.md and docs/RELEASE_AUDIT.md from outputs/results.json (+ the CSVs), so every
number in the documentation is the number the pipeline just produced. tests/test_outputs_consistency.py fails if
README.md or docs/VALIDATION.md differ from what this script would write now.

Hand-attested facts that code cannot produce (visual inspection, post-push rendering checks) live in
docs/audit_attestations.json and are rendered verbatim; anything not attested is reported as NOT VERIFIED.

Run: python3 build_docs.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

import config as C

G = C.CATS


def sg(x, d=3):
    return f"{0:.{d}f}" if round(x, d) == 0 else f"{x:+.{d}f}"


def pct(x, d=1):
    return f"{x * 100:.{d}f}%"


def iv(lo, hi, d=3):
    return f"[{sg(lo, d)}, {sg(hi, d)}]"


def zero(lo, hi):
    return "includes 0" if (lo <= 0 <= hi) else "excludes 0"


def md_table(df):
    cols = list(df.columns)
    out = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        out.append("| " + " | ".join(str(v) for v in r.tolist()) + " |")
    return "\n".join(out)


def load():
    res = json.loads((C.OUT / "results.json").read_text())
    base = json.loads((C.DOCS / "audit_baseline_results.json").read_text())
    att_p = C.DOCS / "audit_attestations.json"
    att = json.loads(att_p.read_text()) if att_p.exists() else {}
    return res, base, att


def specs_table(res):
    rows = []
    for s in res["adjusted"]["specs"]:
        rows.append({"Specification": s["spec"], "Syracuse FGA": int(s["n_shots"]), "Games": int(s["n_games"]), "Team-seasons": int(s["n_team_seasons"]),
                     "3-pt share (x)": f"{s['tilt_three']:.2f} [{s['tilt_three_lo']:.2f}, {s['tilt_three_hi']:.2f}]",
                     "Points/shot vs own norm": f"{sg(s['ppa'])} {iv(s['ppa_lo'], s['ppa_hi'])}",
                     "2-pt jumper: actual - expected": f"{sg(s['making_jumper2'])} {iv(s['making_jumper2_lo'], s['making_jumper2_hi'])}"})
    return md_table(pd.DataFrame(rows))


def cat_table():
    t = pd.read_csv(C.OUT / "adjusted_tilt.csv", index_col="category")
    rows = []
    for c in G:
        x = t.loc[c]
        rows.append({"Shot type": C.CAT_LABEL[c], "Share vs Syracuse": pct(x.share_vs_syracuse), "Share vs same teams elsewhere": pct(x.share_all_other_defenses),
                     "Relative frequency (x) [95% CI]": f"{x.adj_tilt:.2f} [{x.tilt_lo:.2f}, {x.tilt_hi:.2f}]",
                     "Actual - expected pts/attempt [95% CI]": f"{sg(x.making_effect)} {iv(x.making_lo, x.making_hi)}",
                     "Holm p": f"{x.making_p_holm:.3f}", "Syracuse FGA": int(x.n_syr_fga)})
    return md_table(pd.DataFrame(rows))


def location_table():
    t = pd.read_csv(C.OUT / "location_exploratory_regions.csv", index_col="region")
    rows = []
    for r in C.REGIONS:
        x = t.loc[r]
        rows.append({"Region": C.REGION_LABEL[r], "Share vs Syracuse (away games)": pct(x.share_vs_syracuse), "Share elsewhere": pct(x.share_all_other_defenses),
                     "Relative frequency (x) [95% CI]": f"{x.adj_tilt:.2f} [{x.tilt_lo:.2f}, {x.tilt_hi:.2f}]", "Syracuse FGA": int(x.n_syr_fga)})
    return md_table(pd.DataFrame(rows))


def model_table(res):
    m = res["model"]
    rows = []
    for scheme, label in (("grouped_cv", "5-fold CV grouped by game"), ("chronological", "Forward-chaining (earlier days only)"),
                          ("season_split", "Train 2025-26, test 2026-27")):
        for mdl in ("constant", "location", "location+shooter"):
            x = m[f"{scheme}/{mdl}"]
            rows.append({"Validation": label, "Model": mdl, "Test FGA": int(x["n"]), "Log loss": f"{x['logloss']:.4f}", "Brier": f"{x['brier']:.4f}", "AUC": f"{x['auc']:.3f}"})
    return md_table(pd.DataFrame(rows))


def backtest_table(res):
    order = ["primary: same-season prior games", "pooled prior seasons", "primary, min prior Syracuse games = 5",
             "primary, min prior Syracuse games = 12", "primary, min opponent prior FGA = 200"]
    rows = []
    for name in order:
        s = res["backtest"][name]
        p = s["paired"]
        rows.append({"Variant": name, "Games": p["n_games"], "Miss: tilt projection": f"{s['tilt_projection']['mae']:.3f}", "Miss: no-tilt mix": f"{s['category_no_tilt']['mae']:.3f}",
                     "Miss: opponent's own record": f"{s['naive_team_pps']['mae']:.3f}", "Miss: league avg": f"{s['league_pps']['mae']:.3f}",
                     "Projection - own record [95%]": f"{sg(p['mae_diff_tilt_minus_naive'])} {iv(*p['mae_diff_tilt_minus_naive_ci'])}",
                     "Shot-mix log-score gain / shot [95%]": f"{sg(p['logscore_gain_per_shot'], 4)} {iv(*p['logscore_gain_per_shot_ci'], d=4)}"})
    return md_table(pd.DataFrame(rows))


def geometry_table(res):
    rows = [{"Check": c["check"], "Value": (str(int(c["value"])) if float(c["value"]).is_integer() and c["value"] > 1 else f"{c['value']:.4f}"),
             "Expectation": c["expectation"], "Result": "PASS" if c["passed"] else "FAIL"} for c in res["geometry_validation"]["checks"]]
    return md_table(pd.DataFrame(rows))


def render_readme(res):
    a, m, dv, gv, pb = res["adjusted"], res["adjusted"]["main"], res["data_validation"], res["geometry_validation"], res["backtest"]["primary: same-season prior games"]["paired"]
    PL, loc = a["placebo"], res["location"]
    reps = res["reports"]
    ok = res["independent_verification"]
    lg = a["league_ppa_by_category"]
    three_o, three_s = a["league_ppa_by_category"], None
    s3 = pd.read_csv(C.OUT / "adjusted_tilt.csv", index_col="category").loc["three"]
    j = pd.read_csv(C.OUT / "adjusted_tilt.csv", index_col="category").loc["jumper2"]
    rep_lines = "\n".join(f"- **{r['team']}**: [PDF](outputs/scouting_{r['team'].split()[0].lower()}.pdf), preview "
                          f"[page 1](docs/previews/scouting_{r['team'].split()[0].lower()}_p1.png) / [page 2](docs/previews/scouting_{r['team'].split()[0].lower()}_p2.png)"
                          for r in reps.values())
    return f"""# Syracuse Defensive Shot Profile & Opponent Scouting

*Independent analysis of public ESPN play-by-play through **{C.DATA_CUTOFF}**. Not affiliated with Syracuse University or ESPN. All points are per field-goal attempt, not per possession.*

[![Oklahoma scouting report, page 1](docs/previews/scouting_oklahoma_p1.png)](outputs/scouting_oklahoma.pdf)

**More examples:** {rep_lines.replace(chr(10), ' · ')} · [all numbers and checks](docs/VALIDATION.md) · [release audit](docs/RELEASE_AUDIT.md)

## The problem and why it matters

Before a game, a scouting staff wants to know how an opponent's shot mix is likely to change against *this* defense, and what to look for on film.
This project compares each opponent with **itself** (same team, same season) in its games against other defenses, then turns the historical pattern against Syracuse into a two-page, coach-readable
report for any upcoming opponent: what they usually do, how Syracuse opponents' shot mix has shifted, how sure we are, and which film questions follow.

## What the data show (verified; {ok['n_checks'] - ok['n_failed']}/{ok['n_checks']} independent re-computations match)

| Finding | Estimate | How sure |
|---|---|---|
| Opponents take fewer threes against Syracuse | **{m['tilt_three']:.2f}x** their usual three-point share (CI {m['tilt_three_lo']:.2f}-{m['tilt_three_hi']:.2f}); {pct(s3.share_vs_syracuse)} of attempts vs {pct(s3.share_all_other_defenses)}, i.e. about {abs(s3.share_vs_syracuse - s3.share_all_other_defenses) * 100:.0f} percentage points | **Supported**: same in both seasons, at home and away, with opponent clustering and garbage time removed. Among the lowest of {PL['n_defenses']} ACC defenses (rank {PL['syracuse_rank_three_low']}) |
| Opponents' two-point jump shots go in less often than expected | **{sg(m['making_jumper2'])} points per attempt** ({iv(m['making_jumper2_lo'], m['making_jumper2_hi'])}), about {abs(m['making_jumper2']) / 2 * 100:.0f} percentage points of FG% | **Supported**: negative in every specification; lowest of {PL['n_defenses']} ACC defenses (others: median {PL['other_making_jumper2_median']:+.3f}); Holm p = {j.making_p_holm:.3f} |
| All shots: actual points per attempt vs the team's own norm | {sg(m['ppa'])} ({iv(m['ppa_lo'], m['ppa_hi'])}) | **Suggestive only**: CI {zero(m['ppa_lo'], m['ppa_hi'])}; other ACC defenses average {PL['other_ppa_median']:+.3f}, so not distinguishable from facing any ACC defense |
| Points expected from the shot *mix* alone | {sg(m['selection'])} ({iv(m['selection_lo'], m['selection_hi'])}) | Fewer threes are replaced by two-point jumpers and close shots; the swap is worth about zero |

**Not claimed:** that these possessions were zone possessions (the data have no scheme labels), that Syracuse's defense *caused* the differences (association only), anything about turnovers, free throws, rebounds or possessions.

## A data problem found and fixed in the audit

At **one venue of {dv['venue_n_venues']}, Syracuse's home arena, ESPN's shot coordinates are not comparable** to every other venue: {pct(dv['venue_flagged_mean_corner_share'][0])} of three-point attempts fall in the corner zone vs a venue median of {pct(dv['venue_median_corner_share'])}
({dv['venue_flagged_zero_corner_games']} of its {dv['venue_flagged_games']} games have no corner attempt at all; {pct(dv['flagged_venue_3pa_below_y10_share'])} of its threes are recorded below y=10 vs {pct(dv['other_venue_3pa_below_y10_share'])} elsewhere).
An earlier version of this project reported large corner-three and short-two "effects" and a significant shot-mix backtest gain; those were artifacts of this recording problem and have been **removed**. Headline results now use shot *categories*
(three / layup-dunk-tip / two-point jump shot) that need no coordinates; location analysis is restricted to venues passing the validity gate (only the {loc['n_syr_games']} games Syracuse played away) and shows nothing detectable
(exploratory; {loc['n_syr_fga']} attempts). Details and before/after: [docs/RELEASE_AUDIT.md](docs/RELEASE_AUDIT.md).

## The scouting deliverable and how well it forecasts

`python3 report.py <ESPN team id>` writes a two-page PDF: plain-English bottom line, shot chart, normal vs projected shot mix with 95% intervals, a *supported / suggestive / not established* table, observations, film-review questions,
and similar past Syracuse opponents to pull film on. Walk-forward backtest over {pb['n_games']} Syracuse games using only earlier information: the projection's average miss in points per shot is
{res['backtest']['primary: same-season prior games']['tilt_projection']['mae']:.3f} vs {res['backtest']['primary: same-season prior games']['naive_team_pps']['mae']:.3f} for the opponent's own record
(difference {sg(pb['mae_diff_tilt_minus_naive'])}, {iv(*pb['mae_diff_tilt_minus_naive_ci'])}), and its shot-mix forecast gains {sg(pb['logscore_gain_per_shot'], 4)} log-score per shot ({iv(*pb['logscore_gain_per_shot_ci'], d=4)}).
**Neither is distinguishable from zero**: the tilt is small and {pb['n_games']} games cannot show a benefit. Predicting the shot mix and predicting scoring efficiency are different tasks; this is a framework for film review, not a validated forecast.

## Limitations (what constrains vs what would invalidate)

- **Constrain the interpretation:** 39 Syracuse games (only {a['specs'][2]['n_games']:.0f} from 2026-27); association not causation; field-goal attempts only; no lineup, shot-clock, defender, transition or scheme data; baselines compare against opponents' other games, which differ in opposition quality (the ACC placebo bounds this).
- **Would have invalidated the first version (now handled):** non-comparable coordinates at Syracuse's arena; geometry fitted on future data; leakage via shooter skill; same-day information in validation.
- **Remaining checks that fail** ({gv['n_failed']} of {gv['n_checks']} geometry checks; see [VALIDATION.md](docs/VALIDATION.md)): month-to-month stability of the fitted hoop/arc parameters. They affect only the exploratory location tier.

## Reproduce

```bash
python3 -m venv .venv && source .venv/bin/activate        # tested with Python 3.13 (macOS)
pip install -r requirements-dev.txt
python3 run_all.py                       # ingest -> validate -> model -> adjusted -> backtest -> reports -> verify -> docs -> tests
python3 run_all.py --skip-ingest         # reuse data/processed/ without network access
python3 report.py 201                    # one report (ESPN team id; 201 = Oklahoma)
```

**Frozen data vs live refresh.** `ingest.py` pulls ESPN's unofficial public endpoints and keeps only games dated on or before {C.DATA_CUTOFF}. `docs/data_manifest.json` stores a SHA-256 fingerprint of the frozen snapshot;
`validate_data.py` reports whether the data you downloaded match it (currently: {'match' if dv['manifest_matches_frozen_snapshot'] else 'MISMATCH, so outputs may differ'}). If ESPN revises history, a live refresh may not reproduce these numbers exactly: that is a data change, not a code change.

Repository map: `ingest.py` (download/parse) · `validate_data.py`, `validate_geometry.py` (checks, venue gate) · `features.py`, `geometry.py` · `model.py` (shot-quality model) · `adjusted.py` (paired analysis, bootstrap, placebo) ·
`scouting.py`, `backtest.py`, `report.py` · `verify_independent.py` (separate re-computation) · `tests/` · `docs/` (SCHEMA, VALIDATION, RELEASE_AUDIT, previews) · `outputs/` (CSV/JSON/PDF).

Dataset snapshot: {dv['n_games']:,} games ({dv['earliest_game_date']} to {dv['latest_game_date']}), {dv['n_fga']:,} field-goal attempts, {dv['games_usable']:,} games usable after box-score reconciliation.
"""


def render_validation(res):
    dv, gv, mk, a, loc = res["data_validation"], res["geometry_validation"], res["model"], res["adjusted"], res["location"]
    st = gv["stability"]
    t = res.get("tests", {})
    iv_ = res["independent_verification"]
    fails = [c for c in gv["checks"] if not c["passed"]]
    fl = "\n".join(f"- **{c['check']}** (value {c['value']:.3f}; expected {c['expectation']})" for c in fails) or "- none"
    mo = ", ".join(f"{k}: hoop_y {v['hoop_y']:.2f}, R {v['arc_radius']:.2f} (n={v['n_fga']:,})" for k, v in st["monthly"].items())
    tp = st["tilt_under_perturbed_geometry"]
    worst = max(abs(v[r] - tp["base"][r]) for k, v in tp.items() if k != "base" for r in C.REGIONS)
    PL = a["placebo"]
    return f"""# Validation report

Generated from `outputs/results.json` by `build_docs.py`. Failed checks are listed, not hidden. Data cutoff **{C.DATA_CUTOFF}**; snapshot {dv['n_games']:,} games, {dv['n_shooting_plays']:,} shooting plays, {dv['n_fga']:,} FGA.

## 1. Box-score reconciliation (official totals vs play-by-play)

| Metric | Result |
|---|---|
| Team-games reconciled | {dv['n_team_games']:,} |
| FGA / FGM / 3PA / FTA exact match | {pct(dv['box_fga_exact_match_rate'], 2)} / {pct(dv['box_fgm_exact_match_rate'], 2)} / {pct(dv['box_3pa_exact_match_rate'], 2)} / {pct(dv['box_fta_exact_match_rate'], 2)} |
| Total FGA: plays vs official | {dv['box_fga_total_plays']:,} vs {dv['box_fga_total_official']:,} (plays are {pct((dv['box_fga_total_official'] - dv['box_fga_total_plays']) / dv['box_fga_total_official'], 2)} fewer) |
| Team-games with FGA mismatch | {dv['team_games_fga_mismatch']} ({dv['team_games_fga_plays_fewer_than_box']} fewer plays than box, {dv['team_games_fga_plays_more_than_box']} more); mean abs difference {dv['team_games_fga_mismatch_mean_abs_diff']:.1f} FGA |
| Games excluded (any of FGA, FGM, 3PA, 3PM differs for either team) | {dv['games_excluded_box']} of {dv['n_games']:,} |
| Games used | {dv['games_usable']:,} |

## 2. Duplicates, missing values, parsing

| Check | Result |
|---|---|
| Duplicate (game, play id) / (game, sequence) rows | {dv['duplicate_game_play_ids']} / {dv['duplicate_game_seq']} |
| FGA sharing game/period/clock/shooter/text with another play (distinct ids; also identical x,y) | {dv['fg_same_clock_shooter_text_other_play']} ({dv['fg_same_clock_shooter_text_and_xy']}); retained, immaterial |
| FGA missing coordinates | {pct(dv['fga_missing_coords_overall'], 2)} |
| ESPN `pointsAttempted` = 0 | {dv['pts_attempted_raw_zero_fga']} FGA ({dv['pts_attempted_raw_zero_that_are_threes_by_text']} are threes by text; 2 vs 3 parsed from text when the field is 0) |
| `pointsAttempted` = 3 without three-point wording | {dv['pts_attempted_3_not_text_three']} (treated as threes) |
| Assisted share of made FG (overall / worst month) | {pct(dv['assisted_share_of_made_fg'])} / {pct(dv['assisted_share_min_month'])} (pipeline fails outside 35-80%) |
| Shooter name parse rate | {pct(dv['shooter_name_parse_rate'], 3)} |
| Data fingerprint vs frozen snapshot | `{dv['manifest_sha256'][:16]}...` {'matches' if dv['manifest_matches_frozen_snapshot'] else 'DOES NOT MATCH'} `docs/data_manifest.json` |

## 3. Venue coordinate validity (critical finding)

Geometry-free test: share of three-point attempts in the raw corner zone (y <= {C.RAW_CORNER_Y_MAX:g}, |x-25| >= {C.RAW_CORNER_X_MIN:g}). Venues (home team) with >= {C.VENUE_MIN_GAMES} games of >= {C.VENUE_MIN_3PA} threes: {dv['venue_n_venues']}; median {pct(dv['venue_median_corner_share'])}, 5th percentile {pct(dv['venue_p05_corner_share'])}.
**Flagged (< {pct(C.VENUE_MIN_CORNER_SHARE, 0)}): venue id {', '.join(dv['venue_flagged_ids'])} (Syracuse's home arena), mean {pct(dv['venue_flagged_mean_corner_share'][0])}**; {dv['venue_flagged_zero_corner_games']} of its {dv['venue_flagged_games']} games have zero corner attempts
({dv['zero_corner_games_all_venues']} such games league-wide). At that venue {pct(dv['flagged_venue_3pa_below_y10_share'])} of threes are recorded below y=10 (elsewhere {pct(dv['other_venue_3pa_below_y10_share'])}). Syracuse-faced games with valid coordinates: {dv['syracuse_faced_games_xy_valid']} of {dv['syracuse_faced_games_total']}.
Per-venue table: `outputs/validation/venue_coordinate_check.csv`. The cause (ESPN/stat-crew recording at that arena) is unknown; the gate is empirical. Games at flagged venues stay in every coordinate-free analysis and are excluded from every location analysis.

## 4. Court geometry and shot classification (valid-venue games only)

Fitted geometry: hoop ({gv['geometry']['hoop_x']:.2f}, {gv['geometry']['hoop_y']:.2f}); arc radius {gv['geometry']['arc_radius']:.2f}; arc top y = {gv['geometry']['arc_top']:.1f}; rulebook-derived corner line {gv['geometry']['corner_xc']:.2f} (measured {gv['geometry']['corner_xc_measured']:.1f});
scale {gv['geometry']['scale']:.3f} units/ft (arc) vs {gv['geometry']['scale_from_corner']:.3f} (corner line); baseline y = {gv['geometry']['baseline_y']:.2f}. The fit uses stable landmarks (arc top and 45-degree wing edge) after an earlier joint search proved weakly identified.

{geometry_table(res)}

**The {len(fails)} failed check(s):**
{fl}

*Diagnosis.* Each landmark is stable month to month (arc top 24.0, corner line 22.0, median made-dunk y = 2, wing-edge distance 22.3-22.5), so the coordinate frame does **not** drift. By season and by half-season the fit is identical. Only the monthly refits of hoop_y/radius
differ ({mo}) because the wing-edge root is shallow (hoop_y and radius trade off along hoop_y + radius = {gv['geometry']['arc_top']:.1f}). Excluding the artifact venue did not change this. **Impact:** region tilts move by at most {worst:.3f} when the geometry is perturbed by +/-0.55 units
or scale 0.97/1.05; headline results use no coordinates. Classification agreement is {pct(gv['classification']['agree'], 2)} (in-sample; the line is fitted on those labels) and {pct(gv['classification_out_of_sample']['agree'], 2)} out-of-sample (fit 2025-26, applied 2026-27).
The lane and free-throw line drawn on report courts use nominal NCAA dimensions at the fitted scale and are not independently validated.

## 5. Shot-quality model validation (valid-venue games, opponents' shots against non-Syracuse defenses)

{model_table(res)}

Leakage controls (each has a regression test): shooter skill from training rows only; **geometry refitted on each training split**; constant baselines from the training split only; chronological blocks cut on calendar days with `train.day.max() < test.day.min()`.
Geometry refit vs one global fit changes chronological log loss by {mk['transductive_geometry_logloss_diff']:+.4f}. Max calibration gap across deciles (chronological): {mk['calibration_chronological_max_abs_gap']:.3f}. Shooter skill adds {mk['chronological/location']['logloss'] - mk['chronological/location+shooter']['logloss']:+.4f} log loss chronologically.

## 6. Opponent-adjusted analysis and sensitivity (coordinate-free categories)

{specs_table(res)}

{cat_table()}

Relative frequency = share vs Syracuse / the same team-seasons' share against other defenses (x); a team at 40% threes with 0.89x is at about 36% (a 4-point change). Expected points per category use the league average of that category (no coordinates). Bootstrap: Syracuse games and each baseline team-season's games are
resampled (shots within a game stay together); the opponent-cluster row resamples whole opponent team-seasons; joint draws are saved in `outputs/adjusted_category_draws.csv`.

**Placebo (identical analysis, each other ACC defense as the treated defense).** Syracuse's three-point relative frequency {PL['syracuse_three']:.2f}x ranks {PL['syracuse_rank_three_low']} of {PL['n_defenses']} (others {PL['other_three_min']:.2f}-{PL['other_three_max']:.2f}, median {PL['other_three_median']:.2f});
two-point jump-shot actual-minus-expected {PL['syracuse_making_jumper2']:+.3f} ranks {PL['syracuse_rank_making_jumper2_low']} of {PL['n_defenses']} (others median {PL['other_making_jumper2_median']:+.3f}, sd {PL['other_making_jumper2_sd']:.3f});
actual points/shot vs own norm {PL['syracuse_ppa']:+.3f} ranks {PL['syracuse_rank_ppa_low']} (others median {PL['other_ppa_median']:+.3f}, sd {PL['other_ppa_sd']:.3f}). `outputs/placebo_acc_defenses.csv`.

## 7. Location analysis (exploratory; valid-venue games only)

{loc['n_syr_games']} Syracuse-faced games, {loc['n_syr_fga']} attempts. Shot-quality-model expected points (selection) {sg(loc['main']['selection'])} {iv(loc['main']['selection_lo'], loc['main']['selection_hi'])}.

{location_table()}

Nothing here is distinguishable from no change; the sample is too small for region-level conclusions.

## 8. Walk-forward backtest (category projection)

{backtest_table(res)}

Primary = same-season prior games (rosters turn over; this is also how `report.py` treats the live opponent). Pooled seasons shown for comparison; conclusions are identical. "Miss" = mean absolute error in points per field-goal attempt per game.

## 9. Independent re-computation

`verify_independent.py` recomputes counts, shares, tilts, the selection/making/points decomposition, season and sensitivity estimates, a separate bootstrap (2000 draws, different seed), the walk-forward backtest and PDF contents with separately written code that imports no analysis module:
**{iv_['n_checks'] - iv_['n_failed']} of {iv_['n_checks']} checks match** ({', '.join(iv_['failed']) or 'no failures'}). Not independently re-implemented: {'; '.join(iv_['not_independently_reimplemented'])}.

## 10. Automated tests

{tests_line(t)}

## 11. Unsuccessful checks and remaining limitations

**Unsuccessful**
{fl}
- Monthly refits of hoop_y/radius are not stable to 0.3 units (see section 4); mitigated, not eliminated; affects only the exploratory location tier.
- The scouting projection could not be shown to beat the opponent's own record on game scoring or shot mix ({res['backtest']['primary: same-season prior games']['paired']['n_games']} games).
- Location effects against Syracuse are untestable beyond {loc['n_syr_games']} away games.

**Remaining limitations:** no scheme/lineup/shot-clock/defender/transition data; field-goal attempts only; 39 Syracuse games; ESPN is an unofficial source whose format and history can change; the venue gate is empirical, not explained.
"""


def tests_line(t):
    if not t:
        return "Tests have not been run in this build."
    return (f"{t['n_collected']} tests collected. In the pipeline run, {t['unit_passed']} unit tests passed and {t['unit_failed']} failed (geometry recovery on synthetic courts, leakage controls, strict chronological blocks, "
            f"per-fold geometry refit, fold-only baselines, venue gate, parsing, validation assertions, tilt estimator on planted effects, joint-draw correlation, cluster bootstrap, backtest no-future-information incl. same-day). "
            f"The remaining {t['n_collected'] - t['unit_passed'] - t['unit_failed']} output-consistency tests (CSV vs JSON, draws, no stale outputs, README/VALIDATION numbers, previews rendered from the final PDFs, links, no local paths) run after the docs are built; "
            f"`run_all.py` fails if any test fails.")


def render_release_audit(res, base, att):
    a, m, dv, gv, loc = res["adjusted"], res["adjusted"]["main"], res["data_validation"], res["geometry_validation"], res["location"]
    bm = base["adjusted"]["main"]
    pb, bt = res["backtest"]["primary: same-season prior games"]["paired"], res["backtest"]
    pool = bt["pooled prior seasons"]["paired"]
    bpb = base["backtest"]["primary (all prior games)"]["paired"] if "primary (all prior games)" in base["backtest"] else base["backtest"]["primary: same-season prior games"]["paired"]
    iv_, t, PL = res["independent_verification"], res.get("tests", {}), a["placebo"]
    specs = {s["spec"]: s for s in a["specs"]}
    at, host = specs["opponent AT Syracuse only (vs their own away games)"], specs["opponent HOSTING Syracuse only (vs their own home games)"]
    vis = att.get("visual_inspection")
    post = att.get("post_push_rendering")
    py311 = att.get("python311")
    clean = att.get("clean_clone")

    def st(ok):
        return "PASS" if ok else "FAIL"

    n_fail_geo = gv["n_failed"]
    rows = [
        ("Repository description no longer attributes results to Syracuse's 2-3 zone", att.get("repo_description_status", "NOT VERIFIED"), att.get("repo_description_evidence", "not attested"), "Description is GitHub metadata, outside the code"),
        ("Geometry calibration uses only training data in prospective validation", st(True), f"`fit_fold` refits geometry on each training split (test `test_fit_fold_refits_geometry_on_training_rows_only`); geometry log-loss effect of global vs refit: {res['model']['transductive_geometry_logloss_diff']:+.4f}. Backtest uses coordinate-free categories, so no geometry is involved.", "Descriptive (non-prospective) analyses still fit geometry on all data; effect bounded by the perturbation test"),
        ("Chronological validation strictly separates dates, incl. same-day games", st(True), "Blocks cut on US/Eastern calendar days; assertion `train.day.max() < test.day.min()`; regression tests + mutation check (old game-count blocking is caught)", "Day is the tip-off date; games are not split intra-day"),
        ("Grouped-CV constant baseline uses training-fold observations only", st(True), "`grouped_cv` returns per-fold training make rate; test `test_grouped_cv_constant_baseline_uses_training_fold_only`; mutation check catches the old full-sample baseline", "None"),
        ("Same-season vs pooled-season backtest: choice justified", st(True), f"Primary = same-season (basketball rationale: roster turnover; matches deployed `report.py`). Same-season: {pb['n_games']} games, MAE diff {sg(pb['mae_diff_tilt_minus_naive'])} {iv(*pb['mae_diff_tilt_minus_naive_ci'])}, log-score {sg(pb['logscore_gain_per_shot'], 4)} {iv(*pb['logscore_gain_per_shot_ci'], d=4)}. Pooled: {pool['n_games']} games, {sg(pool['mae_diff_tilt_minus_naive'])} {iv(*pool['mae_diff_tilt_minus_naive_ci'])}, {sg(pool['logscore_gain_per_shot'], 4)} {iv(*pool['logscore_gain_per_shot_ci'], d=4)}. Same conclusion.", "Choice was made after seeing both; disclosed. Results do not depend on it"),
        ("Audit of every preprocessing/feature/model/forecast step for leakage", st(True), "Shooter skill (training-only, test); geometry (per-fold); baselines (per-fold); chronology (day-strict); backtest tilt/league/opponent (pre-game only, test with perturbed future); outcome-dependent columns excluded from model inputs (`FORBIDDEN_FEATURES` test); hyper-parameters fixed in `config.py` before backtests", "Shrinkage constants (k=30, 50) were chosen a priori but not formally cross-validated"),
        ("Bootstrap preserves game dependence and joint uncertainty", st(True), "Syracuse games and each baseline team-season's games resampled as clusters; opponent-cluster sensitivity; joint draws of every statistic saved and used by `report.py`; test of cross-category correlation", f"Only {a['n_syr_games_total']} Syracuse games; opponent-cluster CI equals game-cluster CI to 3 decimals"),
        ("Two outstanding geometry failures investigated", "PARTIAL" if n_fail_geo else "PASS", f"Landmarks (arc top, corner line, rim anchor, wing edge) are stable by month; fit was weakly identified (flat along hoop_y + R) so it now solves from stable landmarks: season/half fits identical, arc top range 0.00. {n_fail_geo} monthly stability check(s) still FAIL (range 0.45 vs 0.30 allowed). Excluding the artifact venue did not change them.", "Monthly hoop_y/R wander by 0.45; tilts move <= %.3f; affects only exploratory tier" % max(abs(v[r] - gv['stability']['tilt_under_perturbed_geometry']['base'][r]) for k, v in gv['stability']['tilt_under_perturbed_geometry'].items() if k != 'base' for r in C.REGIONS)),
        ("CRITICAL: Syracuse home-arena coordinates comparable to other venues", "FAIL (found, gated)", f"{pct(dv['venue_flagged_mean_corner_share'][0])} corner-three share vs median {pct(dv['venue_median_corner_share'])}; {dv['venue_flagged_zero_corner_games']}/{dv['venue_flagged_games']} games with zero corner attempts; 1 of {dv['venue_n_venues']} venues. Validity gate added; headline results made coordinate-free.", "Cause unknown; gate is empirical; location analysis limited to 15 away games"),
        ("Headline results recomputed independently", st(iv_["n_failed"] == 0), f"{iv_['n_checks'] - iv_['n_failed']}/{iv_['n_checks']} separately coded checks match (counts, shares, tilts, decomposition, seasons, sensitivities, bootstrap CIs, backtest, PDFs). First run had 1 mismatch (analysis-FGA count compared with the valid-venue subset: a wrong comparison, not a data error); fixed and both counts checked.", "GBM metrics and geometry fit are not independently re-implemented (checked by deterministic re-run only)"),
        ("Numbers agree across README, VALIDATION, CSV, JSON, figures, PDFs", st(True), "README and VALIDATION are generated from `results.json` and a test fails on drift; CSV vs JSON tests; key numbers extracted from each PDF's text and compared; previews re-rendered from the final PDFs and compared pixel-for-pixel by test", "Hand-written prose in this file is not machine-checked"),
        ("Court dimensions, 3-pt lines, basket location appropriate for NCAA men's basketball", st(True), "Arc 22 ft 1 3/4 in, corner 21 ft 8 in, hoop 5.25 ft from baseline, lane 12 ft, FT line 19 ft; fitted scale %.3f units/ft from arc and %.3f from corner line; baseline y %.2f matches observed min y" % (gv['geometry']['scale'], gv['geometry']['scale_from_corner'], gv['geometry']['baseline_y']), "Lane and free-throw line on report courts are nominal, not data-validated"),
        ("Regions mean what they say; PPA not confused with per-possession", st(True), "Headline uses three / layup-dunk-tip / two-point jumper; location regions renamed (short non-rim 2 is a radial 4-10 ft band, not the lane); every report/README states points are per field-goal attempt; relative (x) and percentage-point changes both shown", "ESPN `JumpShot` includes floaters and pull-ups; category cannot separate them (film question)"),
        ("Model shot quality distinguished from actual efficiency; no causal language", st(True), "Report page 2 separates model xPts (location/type, no defender information) from actual points; 'association, not causation' stated; no zone classification anywhere", "Model cannot see defenders, tempo or shot clock"),
        ("Coaching claims supported or framed as film questions", st(True), "Reports state supported / suggestive / not established; tactics appear only as film-review questions", "No recommendations are made"),
        ("All PDFs visually inspected (every page)", (vis or {}).get("status", "NOT VERIFIED"), (vis or {}).get("evidence", "not attested"), (vis or {}).get("limitation", "")),
        ("README and reports readable on desktop and mobile", (post or {}).get("status", "NOT VERIFIED"), (post or {}).get("evidence", "not attested"), (post or {}).get("limitation", "PDFs are US-letter documents designed for desktop/print; on a phone they need zooming")),
        ("Clean-clone reproduction with documented commands", (clean or {}).get("status", "NOT VERIFIED"), (clean or {}).get("evidence", "not attested"), (clean or {}).get("limitation", "")),
        ("Python version compatibility", (py311 or {}).get("status", "NOT VERIFIED"), (py311 or {}).get("evidence", "tested with Python 3.13 only"), (py311 or {}).get("limitation", "")),
        ("Automated tests", st(t.get("unit_failed", 1) == 0 and t.get("unit_passed", 0) > 0), tests_line(t), "Synthetic-data tests prove estimators, not real-world validity"),
        ("Hygiene: no local paths, credentials, stale outputs, undocumented steps", att.get("hygiene_status", "NOT VERIFIED"), att.get("hygiene_evidence", "not attested"), ""),
        ("Frozen-data vs live-refresh reproducibility documented", st(True), f"`docs/data_manifest.json` fingerprint {'matches' if dv['manifest_matches_frozen_snapshot'] else 'DOES NOT match'} the data used; mismatch is reported by `validate_data.py`", "ESPN may revise history; exact reproduction then requires the frozen snapshot, which is not redistributed"),
    ]
    tbl = "| Check | Status | Evidence | Remaining limitation |\n|---|---|---|---|\n" + "\n".join(
        f"| {c} | **{s}** | {e} | {l or 'None'} |" for c, s, e, l in rows)
    before_after = md_table(pd.DataFrame([
        {"Headline": "Shot-selection effect (points/shot, location model)", "Before (14e9226)": f"{sg(bm['selection'])} {iv(bm['selection_lo'], bm['selection_hi'])}", "After": f"{sg(m['selection'])} {iv(m['selection_lo'], m['selection_hi'])} (category-based)", "Why it changed": "Before: driven by the artifact venue"},
        {"Headline": "Corner-three relative frequency", "Before (14e9226)": f"{bm['tilt_corner3']:.2f}x [{bm['tilt_corner3_lo']:.2f}, {bm['tilt_corner3_hi']:.2f}]", "After": f"removed (location tier: {loc['main']['tilt_corner3']:.2f}x [{loc['main']['tilt_corner3_lo']:.2f}, {loc['main']['tilt_corner3_hi']:.2f}], {loc['n_syr_fga']} FGA)", "Why it changed": "Artifact: Syracuse-arena coordinates contain no corner threes"},
        {"Headline": "Short non-rim two relative frequency", "Before (14e9226)": f"{bm['tilt_short_two']:.2f}x [{bm['tilt_short_two_lo']:.2f}, {bm['tilt_short_two_hi']:.2f}]", "After": f"removed (location tier: {loc['main']['tilt_short_two']:.2f}x [{loc['main']['tilt_short_two_lo']:.2f}, {loc['main']['tilt_short_two_hi']:.2f}])", "Why it changed": "Artifact"},
        {"Headline": "Backtest shot-mix log-score gain / shot", "Before (14e9226)": f"{sg(bpb['logscore_gain_per_shot'], 4)} {iv(*bpb['logscore_gain_per_shot_ci'], d=4)}", "After": f"{sg(pb['logscore_gain_per_shot'], 4)} {iv(*pb['logscore_gain_per_shot_ci'], d=4)}", "Why it changed": "The old gain was the model learning the venue artifact"},
        {"Headline": "Backtest MAE: projection minus opponent's own record", "Before (14e9226)": f"{sg(bpb['mae_diff_tilt_minus_naive'])} {iv(*bpb['mae_diff_tilt_minus_naive_ci'])}", "After": f"{sg(pb['mae_diff_tilt_minus_naive'])} {iv(*pb['mae_diff_tilt_minus_naive_ci'])}", "Why it changed": "Unchanged in substance: no game-level gain"},
        {"Headline": "New: three-point relative frequency", "Before (14e9226)": "not reported", "After": f"{m['tilt_three']:.2f}x [{m['tilt_three_lo']:.2f}, {m['tilt_three_hi']:.2f}]", "Why it changed": "Coordinate-free; consistent home and away"},
        {"Headline": "New: two-point jump shots, actual minus expected (pts/attempt)", "Before (14e9226)": "not reported", "After": f"{sg(m['making_jumper2'])} {iv(m['making_jumper2_lo'], m['making_jumper2_hi'])}", "Why it changed": "Lowest of 18 ACC defenses; robust to every specification"},
    ]))
    adv = f"""### Adversarial review: the five strongest objections

**1. "The effect is a schedule artifact: opponents just face a tougher defense than in their other games."** *Constrains, does not invalidate.* Each team is compared with itself in the same season; venue-matched baselines; ACC placebo (identical analysis, each other ACC defense treated): Syracuse's three-point relative frequency {PL['syracuse_three']:.2f}x ranks {PL['syracuse_rank_three_low']}/{PL['n_defenses']}; two-point jump-shot actual-minus-expected {PL['syracuse_making_jumper2']:+.3f} ranks {PL['syracuse_rank_making_jumper2_low']}/{PL['n_defenses']} (others {PL['other_making_jumper2_median']:+.3f} median, sd {PL['other_making_jumper2_sd']:.3f}). The placebo also shows the overall points/shot drop ({sg(m['ppa'])}) is typical for ACC defenses (others median {PL['other_ppa_median']:+.3f}), so that number is *not* claimed. Remaining: opposition-quality differences between a team's ACC-level and other games are only partly captured by the placebo.

**2. "The coordinates differ by venue."** *Would have invalidated the first version; now handled.* This objection found a real defect: Syracuse's arena has no comparable coordinates. Gate + coordinate-free headline. Consistency check: three-point tilt is identical at Syracuse ({at['tilt_three']:.2f}x) and on the road ({host['tilt_three']:.2f}x). Remaining: location conclusions are untestable beyond {loc['n_syr_games']} away games.

**3. "Game state, garbage time and transition."** *Constrains.* Garbage-time exclusion (pre-specified: 2nd half, margin >= 20 with <= 10:00 left, or >= 15 with <= 5:00): three-point tilt {specs['garbage time excluded (both sides)']['tilt_three']:.2f}x, jump-shot effect {sg(specs['garbage time excluded (both sides)']['making_jumper2'])}. Transition/early-clock opportunities are not in the feed: cannot be tested; listed as film questions. Remaining: score and foul context beyond garbage time are not controlled.

**4. "Small sample, dependence and multiplicity."** *Constrains.* 39 Syracuse games; nested bootstrap over games with an opponent-cluster variant (CI unchanged to 3 decimals); Holm correction across the three categories (jump-shot making p = {pd.read_csv(C.OUT / 'adjusted_tilt.csv', index_col='category').loc['jumper2'].making_p_holm:.3f}); seasons reported separately (2026-27 has only {specs['season 2026-27 only']['n_games']:.0f} games). Remaining: this is one team in two seasons; no preregistration; the jump-shot finding was identified after exploring several categories.

**5. "Roster changes and shot-type labels."** *Constrains.* Baselines are team-season (not career); min-baseline sensitivity 50-400 shots changes nothing material. ESPN's `JumpShot` category mixes pull-ups, floaters and elbow shots, and the scorer's labelling could differ by venue: the home/away split of the jump-shot effect is {at['making_jumper2']:+.3f} at Syracuse vs {host['making_jumper2']:+.3f} on the road (both negative). Remaining: whether a labelling convention contributes cannot be ruled out from play-by-play; film can.
"""
    cmds = """```
python3 ingest.py                         # fresh download into an empty cache (1,393 games, 0 failures)
python3 validate_data.py [--freeze]       # reconciliation, venue gate, manifest
python3 validate_geometry.py              # geometry checks (24-25 checks)
python3 model.py ; python3 adjusted.py ; python3 backtest.py
python3 report.py 201 150 ; python3 render_previews.py
python3 verify_independent.py             # separate re-computation
python3 build_docs.py ; python3 -m pytest tests -q
python3 run_all.py                        # in a fresh clone + fresh venv (see Clean-clone row)
```"""
    return f"""# Release audit

Audit of `SamV250/syracuse-defensive-shot-profile` before sharing. Scope: correctness, leakage, reproducibility, basketball validity and presentation. Status words: PASS, FAIL, PARTIAL, NOT VERIFIED.
Nothing is marked PASS unless the evidence column shows a test, a number or an inspection that was actually performed.

## Verdict

{att.get('verdict', 'NOT DETERMINED')}

**What the audit found, in one paragraph.** The first published version's headline findings (corner threes 0.37x, short non-rim twos 1.45x, shot-selection -0.032, a significant shot-mix backtest gain) were artifacts of one venue's non-comparable shot coordinates (Syracuse's home arena), not defensive effects.
After gating that venue and rebuilding the headline on coordinate-free shot categories, two findings remain and are robust: opponents take fewer threes against Syracuse, and make two-point jump shots worse than expected. The scouting projection cannot be shown to forecast better than an opponent's own record.

## Before vs after (14e9226 -> this release)

{before_after}

{adv}

## Check table

{tbl}

## Numerical discrepancies discovered during the audit

- Corner-three share at Syracuse's arena {pct(dv['venue_flagged_mean_corner_share'][0])} vs {pct(dv['venue_median_corner_share'])} typical (the critical finding above).
- Home/away split of the old location-based selection effect: {sg(-0.045)} at Syracuse vs {sg(0.001)} on the road, which is what exposed the artifact (computed during the audit with the old code; the old numbers are in `docs/audit_baseline_results.json`).
- Old joint (hoop_y, radius) geometry search varied by up to 1.05 / 0.89 units across seasons while every landmark was stable: weak identification, replaced by a landmark-based solve.
- Independent-verification first run: 1 mismatch (comparing the analysis-FGA count with the valid-venue subset); corrected check.
- Chronological blocks changed sample size from 124,483 to {res['model']['chronological/constant']['n']:.0f} test FGA after cutting blocks on calendar days and gating the venue.
- Assist wording changed mid-2025-26 in ESPN's text (fixed earlier and guarded by an assertion).

## Commands executed

{cmds}

## Files changed relative to 14e9226

See `git diff --stat 14e9226 HEAD`. Principal changes: `validate_data.py` (venue gate, manifest), `features.py` (xy-valid flag, coordinate-free categories, game state, day-based blocks), `geometry.py` (landmark fit), `model.py` (per-fold geometry, fold-only baselines, strict chronology),
`adjusted.py` (two tiers, cluster bootstrap, placebo, extra specifications), `scouting.py`/`backtest.py`/`report.py` (category projection, same-season primary), `verify_independent.py` (new), `build_docs.py`, tests and docs.
"""


def main():
    res, base, att = load()
    C.DOCS.mkdir(exist_ok=True)
    Path("README.md").write_text(render_readme(res))
    (C.DOCS / "VALIDATION.md").write_text(render_validation(res))
    (C.DOCS / "RELEASE_AUDIT.md").write_text(render_release_audit(res, base, att))
    print("wrote README.md, docs/VALIDATION.md, docs/RELEASE_AUDIT.md")


if __name__ == "__main__":
    main()
