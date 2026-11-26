"""Render README.md and docs/VALIDATION.md from outputs/results.json (+ the CSVs), so every number in
the documentation is the number the pipeline just produced. tests/test_outputs_consistency.py fails
if either file differs from what this script would write now.

Run: python3 build_docs.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

import config as C

R = C.REGIONS


def f3(x):
    return f"{x:.3f}"


def sg(x, d=3):
    return f"{x:+.{d}f}"


def pct(x, d=1):
    return f"{x*100:.{d}f}%"


def iv(lo, hi, d=3):
    return f"[{lo:+.{d}f}, {hi:+.{d}f}]"


def excl0(lo, hi):
    return "excludes 0" if (lo > 0 or hi < 0) else "includes 0"


def md_table(df):
    cols = list(df.columns)
    out = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        out.append("| " + " | ".join(str(v) for v in r.tolist()) + " |")
    return "\n".join(out)


def specs_table(res):
    rows = []
    for s in res["adjusted"]["specs"]:
        rows.append({"Specification": s["spec"], "Syracuse FGA": int(s["n_shots"]), "Games": int(s["n_games"]),
                     "Team-seasons": int(s["n_team_seasons"]),
                     "Shot selection (pts/shot)": f"{sg(s['selection'])} {iv(s['selection_lo'], s['selection_hi'])}",
                     "Shot making (pts/shot)": f"{sg(s['making'])} {iv(s['making_lo'], s['making_hi'])}"})
    return md_table(pd.DataFrame(rows))


def region_table(res):
    reg = pd.read_csv(C.OUT / "adjusted_tilt.csv", index_col="region")
    rows = []
    for r in R:
        x = reg.loc[r]
        rows.append({"Region": C.REGION_LABEL[r], "Share vs Syracuse": pct(x.share_vs_syracuse), "Share vs other defenses": pct(x.share_all_other_defenses),
                     "Tilt (same teams, same season) [95% CI]": f"{x.adj_tilt:.2f}x [{x.tilt_lo:.2f}, {x.tilt_hi:.2f}]",
                     "Making effect (pts/shot) [95% CI]": f"{sg(x.making_effect)} {iv(x.making_lo, x.making_hi)}",
                     "Holm p (making)": f"{x.making_p_holm:.3f}", "Syracuse FGA": int(x.n_syr_fga)})
    return md_table(pd.DataFrame(rows))


def model_table(res):
    m = res["model"]
    rows = []
    for scheme, label in (("grouped_cv", "5-fold CV grouped by game"), ("chronological", "Forward-chaining (train on earlier games only)"),
                          ("season_split", "Train 2025-26, test 2026-27")):
        for mdl in ("constant", "location", "location+shooter"):
            x = m[f"{scheme}/{mdl}"]
            rows.append({"Validation": label, "Model": mdl, "Test FGA": int(x["n"]), "Log loss": f"{x['logloss']:.4f}",
                         "Brier": f"{x['brier']:.4f}", "AUC": f"{x['auc']:.3f}"})
    return md_table(pd.DataFrame(rows))


def backtest_table(res):
    rows = []
    order = ["primary (all prior games)", "same-season prior games only", "min prior Syracuse games = 5",
             "min prior Syracuse games = 12", "min opponent prior FGA = 200"]
    for name in [o for o in order if o in res["backtest"]]:
        s = res["backtest"][name]
        p = s["paired"]
        rows.append({"Variant": name, "Games": p["n_games"], "MAE tilt projection": f3(s["tilt_projection"]["mae"]),
                     "MAE no-tilt regional": f3(s["regional_no_tilt"]["mae"]), "MAE opponent PPS to date": f3(s["naive_team_pps"]["mae"]),
                     "MAE league avg": f3(s["league_pps"]["mae"]),
                     "Tilt - naive MAE [95%]": f"{sg(p['mae_diff_tilt_minus_naive'])} {iv(*p['mae_diff_tilt_minus_naive_ci'])}",
                     "Shot-mix log-score gain / shot [95%]": f"{sg(p['logscore_gain_per_shot'])} {iv(*p['logscore_gain_per_shot_ci'])}"})
    return md_table(pd.DataFrame(rows))


def geometry_table(res):
    rows = [{"Check": c["check"], "Value": (str(int(c["value"])) if float(c["value"]).is_integer() and c["value"] > 1 else f"{c['value']:.4f}"),
             "Expectation": c["expectation"], "Result": "PASS" if c["passed"] else "FAIL"} for c in res["geometry_validation"]["checks"]]
    return md_table(pd.DataFrame(rows))


def ctx(res):
    a, m, bt, dv, gv = res["adjusted"], res["adjusted"]["main"], res["backtest"]["primary (all prior games)"], res["data_validation"], res["geometry_validation"]
    pb = bt["paired"]
    specs = a["specs"]
    sel = [s["selection"] for s in specs]
    s25, s26 = [s for s in specs if s["spec"].startswith("season")]
    mk = res["model"]
    reg = pd.read_csv(C.OUT / "adjusted_tilt.csv", index_col="region")
    best_reg = reg.making_p_holm.idxmin()
    reports = res["reports"]
    return dict(a=a, m=m, bt=bt, pb=pb, dv=dv, gv=gv, specs=specs, sel=sel, s25=s25, s26=s26, mk=mk, reg=reg, best_reg=best_reg, reports=reports)


def render_readme(res):
    x = ctx(res)
    m, pb, dv, gv, mk, reg = x["m"], x["pb"], x["dv"], x["gv"], x["mk"], x["reg"]
    br = reg.loc[x["best_reg"]]
    chrono_gain = mk["chronological/constant"]["logloss"] - mk["chronological/location"]["logloss"]
    shooter_gain = mk["chronological/location"]["logloss"] - mk["chronological/location+shooter"]["logloss"]
    previews = "\n".join(f"![{Path(p).stem}](docs/previews/{Path(p).stem}_p{i}.png)" for p in sorted(Path(r["pdf"]).as_posix() for r in x["reports"].values())
                         for i in (1, 2))
    rep_lines = "\n".join(f"- **{r['team']}**: {r['games']} games, {r['fga']} FGA; regional-efficiency PPS {r['baseline_pps']:.3f} -> projected {r['projected_pps']:.3f} "
                          f"({sg(r['delta'])}, 95% interval {iv(r['delta_lo'], r['delta_hi'])}, {excl0(r['delta_lo'], r['delta_hi'])})"
                          for r in x["reports"].values())
    sel_range = (min(x["sel"]), max(x["sel"]))
    return f"""# Syracuse Defensive Shot Profile & Opponent Scouting

Independent, reproducible analysis of how opponents' shots differ when they play Syracuse, plus a two-page opponent scouting report generator.
Built from public ESPN play-by-play (data through **{C.DATA_CUTOFF}**). Not affiliated with or endorsed by Syracuse University or ESPN.

> **Scope note.** The data contain no defensive-scheme labels. Everything below describes *shots taken against Syracuse*; it does **not**
> establish that those possessions were zone possessions, and it makes no claim about why the shot profile differs.

## Executive summary

- **Shot selection differs, and it survives the controls.** Compared with *the same team in the same season* against other defenses, opponents' shots against
  Syracuse are worth **{abs(m['selection']):.3f} points/shot less** by location (effect {sg(m['selection'])}, 95% CI {iv(m['selection_lo'], m['selection_hi'])}, {m['n_shots']:.0f} FGA, {m['n_games']:.0f} games). The sign is negative in both seasons
  ({sg(x['s25']['selection'])} in 2025-26 with {x['s25']['n_games']:.0f} games; {sg(x['s26']['selection'])} in 2026-27, a larger estimate that rests on only {x['s26']['n_games']:.0f} games) and in every sensitivity specification
  (range {sg(sel_range[0])} to {sg(sel_range[1])}).
- **The mix shift is concentrated in two regions.** Corner threes are {reg.loc['corner3'].adj_tilt:.2f}x as common (95% CI {reg.loc['corner3'].tilt_lo:.2f}-{reg.loc['corner3'].tilt_hi:.2f}); short non-rim twos (4-10 ft) are
  {reg.loc['short_two'].adj_tilt:.2f}x as common ({reg.loc['short_two'].tilt_lo:.2f}-{reg.loc['short_two'].tilt_hi:.2f}).
- **No detectable shot-making difference overall:** {sg(m['making'])} points/shot {iv(m['making_lo'], m['making_hi'])} ({excl0(m['making_lo'], m['making_hi'])}).
  One exploratory regional signal ({C.REGION_LABEL[x['best_reg']]}: {sg(br.making_effect)} pts/shot, Holm-adjusted p = {br.making_p_holm:.3f}) was one of five regions tested and is treated as a lead for film, not a finding.
- **The scouting projection forecasts shot mix, not game points.** Walk-forward over {pb['n_games']} Syracuse games using only earlier information, the tilt improves the
  shot-mix forecast ({sg(pb['logscore_gain_per_shot'])} log-score/shot, {iv(*pb['logscore_gain_per_shot_ci'])}) but does **not** beat the opponent's own PPS-to-date at predicting game PPS
  (MAE difference {sg(pb['mae_diff_tilt_minus_naive'])}, {iv(*pb['mae_diff_tilt_minus_naive_ci'])}). Treat projected-PPS changes as directional.
- **Data quality is documented, not assumed:** {pct(dv['box_fga_exact_match_rate'])} of team-games reconcile exactly to official box-score FGA; {dv['games_excluded_box']} games that do not are excluded.
  Court geometry is calibrated from the data (scale {gv['geometry']['scale']:.3f} units/ft); {gv['n_failed']} of {gv['n_checks']} geometry checks failed and are explained in [docs/VALIDATION.md](docs/VALIDATION.md).

## Scouting report previews

{rep_lines}

{previews}

Page 1 is the regional-efficiency projection with the shot chart on the calibrated court and data-derived observations; page 2 is the separate model-based shot quality, the backtest evidence,
film-review questions and similar past Syracuse opponents. PDFs: `outputs/scouting_*.pdf`.

## Verified findings (all numbers generated from `outputs/results.json`)

### Opponent-adjusted effects and robustness (team-season control, nested bootstrap, {C.N_BOOT} draws)

{specs_table(res)}

### Region tilt and exploratory region-level shot making

{region_table(res)}

Tilt = share of Syracuse-faced FGA in a region / the same team-seasons' share against other defenses, weighted by shots taken against Syracuse. Region-level making effects are exploratory (5 comparisons, Holm-adjusted).

### Shot-quality model validation (opponents' shots against non-Syracuse defenses only)

{model_table(res)}

Held-out performance is similar under random-grouped, chronological and cross-season validation (log loss gain over constant, chronological: {chrono_gain:.4f}). Shooter skill, now computed from training folds only,
adds {shooter_gain:+.4f} log loss in chronological validation, i.e. essentially nothing; location and shot type carry the model. Max calibration gap across deciles (chronological): {mk['calibration_chronological_max_abs_gap']:.3f}.

### Backtest of the scouting projection

{backtest_table(res)}

Methods and hyper-parameters were fixed in `config.py` before the backtest; the table shows sensitivity, not tuning.

## Methodology

1. **Ingest** (`ingest.py`): ESPN game summaries for the ACC, every team that has Syracuse on its schedule, and all of those teams' games dated on or before {C.DATA_CUTOFF}. Every shooting play keeps its ESPN play id.
2. **Validate** (`validate_data.py`, `validate_geometry.py`): schema/duplicate/date assertions; reconciliation of play-derived FGA, FGM, 3PA, 3PM, FTA, FTM to box scores per team-game; games that fail are excluded; coordinate coverage; parser-regression guards.
3. **Geometry** (`geometry.py`): hoop centre, three-point arc and corner line are *fitted* from the data (not assumed to be feet); regions are defined by calibrated distance and the fitted corner/arc break:
   rim (<= 4 ft), short non-rim 2 (4-10 ft, radial band - **not** the lane), long 2 (> 10 ft), corner 3, above-break 3.
4. **Shot model** (`model.py`): gradient-boosted P(make) on location, type, period and shrunk shooter skill. Skill is computed from training observations only (leave-own-game-out within training; training-only totals for held-out rows). Validated randomly, chronologically and across seasons.
5. **Adjusted effects** (`adjusted.py`): paired comparison against each opponent's own team-season record elsewhere; out-of-fold predictions; nested bootstrap over Syracuse games and baseline games; complete joint draws saved to `outputs/adjusted_tilt_draws.csv`.
6. **Scouting projection** (`scouting.py`, `report.py`): regional shrunk PPS re-weighted by the tilt; uncertainty pairs each complete joint tilt draw with an opponent-game resample. This is **not** the expected-points model, which is reported separately.
7. **Backtest** (`backtest.py`): walk-forward, strictly pre-game information, against naive baselines.

## Limitations

- No scheme labels: results are about shots against Syracuse, not zone possessions or any coverage.
- {m['n_games']:.0f} Syracuse games; the 2026-27 season has only {x['s26']['n_games']:.0f}. Single-opponent reports have wide intervals and an opponent's projected PPS change usually includes 0.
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

Dataset snapshot: {dv['n_games']:,} games ({dv['earliest_game_date']} to {dv['latest_game_date']}), {dv['n_fga']:,} field-goal attempts, {dv['games_usable']:,} usable games after box-score reconciliation.
"""


def render_validation(res):
    x = ctx(res)
    dv, gv, mk = x["dv"], x["gv"], x["mk"]
    t = res.get("tests", {})
    failed = gv["failed"]
    fl = "\n".join(f"- **{f}**" for f in failed) or "- none"
    return f"""# Validation report

Everything here is generated from `outputs/results.json` by `build_docs.py`. Failed checks are listed, not hidden.
Data cutoff: **{C.DATA_CUTOFF}**. Snapshot: {dv['n_games']:,} games, {dv['n_shooting_plays']:,} shooting plays, {dv['n_fga']:,} FGA.

## 1. Box-score reconciliation (official totals vs. play-by-play)

| Metric | Result |
|---|---|
| Team-games reconciled | {dv['n_team_games']:,} |
| FGA exact match | {pct(dv['box_fga_exact_match_rate'], 2)} |
| FGM exact match | {pct(dv['box_fgm_exact_match_rate'], 2)} |
| 3PA exact match | {pct(dv['box_3pa_exact_match_rate'], 2)} |
| FTA exact match | {pct(dv['box_fta_exact_match_rate'], 2)} |
| Total FGA: plays vs official | {dv['box_fga_total_plays']:,} vs {dv['box_fga_total_official']:,} (plays are {pct((dv['box_fga_total_official']-dv['box_fga_total_plays'])/dv['box_fga_total_official'], 2)} fewer) |
| Team-games with FGA mismatch | {dv['team_games_fga_mismatch']} ({dv['team_games_fga_plays_fewer_than_box']} with fewer plays than box, {dv['team_games_fga_plays_more_than_box']} with more); mean abs difference {dv['team_games_fga_mismatch_mean_abs_diff']:.1f} FGA |
| Games excluded (any of FGA, FGM, 3PA, 3PM differs from box score for either team) | {dv['games_excluded_box']} of {dv['n_games']:,} |
| Games excluded (coordinate coverage < {pct(C.MIN_GAME_COORD_COVERAGE, 0)}) | {dv['games_excluded_coords']} |
| Games used | {dv['games_usable']:,} |

Policy: a game is used only if both teams' FGA, FGM, 3PA and 3PM equal the box score and >= {pct(C.MIN_GAME_COORD_COVERAGE, 0)} of its field goals carry coordinates. Per-game detail: `outputs/validation/game_usability.csv`, `box_score_reconciliation.csv`.

## 2. Duplicates, missing values, parsing

| Check | Result |
|---|---|
| Duplicate (game, play id) rows | {dv['duplicate_game_play_ids']} |
| Duplicate (game, sequence number) rows | {dv['duplicate_game_seq']} |
| FGA sharing game/period/clock/shooter/text with another play (distinct play ids; plausible rapid sequences) | {dv['fg_same_clock_shooter_text_other_play']}; of these also identical x,y: {dv['fg_same_clock_shooter_text_and_xy']} (retained, immaterial) |
| FGA missing coordinates (all games / used games) | {pct(dv['fga_missing_coords_overall'], 2)} / {pct(dv['fga_missing_coords_usable_games'], 2)} |
| FGA with ESPN `pointsAttempted` = 0 | {dv['pts_attempted_raw_zero_fga']} ({dv['pts_attempted_raw_zero_that_are_threes_by_text']} are made/missed threes by text; 2 vs 3 is parsed from text when the field is 0) |
| `pointsAttempted` = 3 without three-point wording | {dv['pts_attempted_3_not_text_three']} (treated as threes; ESPN's field is trusted when it says 3) |
| Assisted share of made FG (overall / worst month) | {pct(dv['assisted_share_of_made_fg'])} / {pct(dv['assisted_share_min_month'])} (guard fails the pipeline outside 35-80%) |
| Shooter name parse rate | {pct(dv['shooter_name_parse_rate'], 3)} |

## 3. Court geometry and shot classification

Fitted geometry: hoop ({gv['geometry']['hoop_x']:.2f}, {gv['geometry']['hoop_y']:.2f}), arc radius {gv['geometry']['arc_radius']:.2f}, corner line {gv['geometry']['corner_xc']:.2f} units from centre,
scale {gv['geometry']['scale']:.3f} units/ft (arc) vs {gv['geometry']['scale_from_corner']:.3f} (corner line); arc/corner break {gv['geometry']['break_y']:.2f}; baseline y = {gv['geometry']['baseline_y']:.2f}.

{geometry_table(res)}

Notes on the failures: {len(failed)} check(s) failed.
{fl}

*Diagnosis.* By season the fit is stable. Monthly/half-season refits differ because the hoop y-coordinate and arc radius are only weakly identified separately in some sub-periods (they trade off along hoop_y + radius, the arc top, which is stable). Monthly refits {json_stab(res)} The decisive test is impact: region tilts move by at most {max_tilt_shift(res):.3f} under geometry perturbations of the observed spread, and the corner-line/arc scale agree to within {abs(gv['geometry']['scale_from_arc']-gv['geometry']['scale_from_corner']):.4f}.
The classification check is **in-sample** for the two/three label (the line is fitted on those labels); the 2025-26 -> 2026-27 row is out-of-sample. The lane and free-throw line drawn on report courts use nominal NCAA dimensions at the fitted scale and are not independently validated.

## 4. Model validation

{model_table(res)}

Leakage controls: shooter skill is computed from training observations only (`model.SkillTable`); tested in `tests/test_model_leakage.py` (flipping every held-out outcome leaves held-out skill unchanged). Chronological validation asserts `train.date.max() <= test.date.min()`.

## 5. Opponent adjustment and sensitivity

{specs_table(res)}

## 6. Backtest

{backtest_table(res)}

## 7. Automated tests

{tests_line(t)}

## 8. Unsuccessful checks, corrections to earlier versions, and remaining limitations

**Unsuccessful or partial checks**
{fl}
- Geometry refits by calendar month are not stable in hoop y / radius individually (see section 3); mitigated, not eliminated.
- 2026-27 contains only {x['s26']['n_games']:.0f} Syracuse games; its effect estimates are wide and are reported only as a consistency check.
- The walk-forward backtest cannot show a game-level PPS gain for the tilt projection (it does not beat the opponent's own PPS to date).

**Corrections relative to the first published version of this project**
- Reframed from "zone defense" to *shots against Syracuse*; the data contain no scheme labels.
- Hoop location was previously (25, 2.75) from a variance-minimising fit; the calibrated hoop is ({gv['geometry']['hoop_x']:.2f}, {gv['geometry']['hoop_y']:.2f}). Distances and every region boundary changed.
- {dv['pts_attempted_raw_zero_fga']} FGA with `pointsAttempted` = 0 were silently dropped before ({dv['pts_attempted_raw_zero_that_are_threes_by_text']} of them threes); they are now classified from text.
- Shooter skill previously used all non-Syracuse games, including held-out ones (leakage); it is now fold-safe and chronological validation was added.
- "Paint" was a radial band (5-11 units) and is now the explicitly radial *short non-rim 2* region (4-10 ft); it is not the lane.
- The opponent baseline was per team across seasons and ignored baseline noise; it is now per team-season with a nested bootstrap, and joint tilt draws are used by the reports.
- A parser bug (assist text changed format mid-2025-26) would have reported a 0% assisted rate for 2026-27 teams; fixed and guarded.
- Sample sizes and intervals reported earlier (e.g. a 59.5k-shot baseline) are superseded by the numbers in this report.

**Remaining limitations**
No scheme/lineup/shot-clock/possession context; no turnovers, fouls, free throws or rebounds; small Syracuse sample; ESPN is an unofficial source whose format can change; the geometry fit is weakly identified in some sub-periods.
"""


def json_stab(res):
    mo = res["geometry_validation"]["stability"]["monthly"]
    return "(" + "; ".join(f"{k}: hoop_y {v['hoop_y']:.2f}, R {v['arc_radius']:.2f}" for k, v in mo.items()) + ")."


def max_tilt_shift(res):
    t = res["geometry_validation"]["stability"]["tilt_under_perturbed_geometry"]
    base = t["base"]
    return max(abs(v[r] - base[r]) for k, v in t.items() if k != "base" for r in R)


def tests_line(t):
    if not t:
        return "Tests have not been run in this build."
    return (f"{t['n_collected']} tests collected. In the pipeline run, {t['unit_passed']} unit tests passed and {t['unit_failed']} failed "
            f"(geometry recovery on synthetic courts, leakage controls, chronological blocks, parsing, validation assertions, tilt estimator on planted effects, joint-draw correlation, "
            f"backtest no-future-information, projection shrinkage). The remaining {t['n_collected'] - t['unit_passed'] - t['unit_failed']} output-consistency tests "
            f"(CSV vs results, draw completeness, no stale outputs, README/VALIDATION numbers, PDF contents) run after the docs are built; `run_all.py` fails if any test fails.")


def main():
    res = json.loads((C.OUT / "results.json").read_text())
    C.DOCS.mkdir(exist_ok=True)
    Path("README.md").write_text(render_readme(res))
    (C.DOCS / "VALIDATION.md").write_text(render_validation(res))
    print("wrote README.md and docs/VALIDATION.md")


if __name__ == "__main__":
    main()
