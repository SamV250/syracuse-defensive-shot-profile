"""Data validation: hard assertions + a reconciliation audit against official box scores.

`assert_valid(shots, games)` raises AssertionError on structural problems (schema, duplicate plays,
dates after the cutoff, impossible coordinates). `audit(shots, games)` returns descriptive statistics
(box-score reconciliation, coordinate coverage, duplicate checks) and the per-game usability table
that the analysis uses to decide which games enter location-based models.

Run: python3 validate_data.py   -> writes outputs/validation/*.csv and merges results.json
"""
import numpy as np
import pandas as pd

import config as C
import results

SHOT_COLUMNS = {
    "game_id": "object", "play_id": "object", "seq": "object", "date": "datetime64[ns, UTC]",
    "season": "int", "team_id": "object", "def_team_id": "object", "is_home": "bool",
    "shooter_id": "object", "shooter_name": "object", "period": "int", "clock": "object",
    "type": "object", "text": "object", "made": "bool", "points_attempted_raw": "float",
    "is3": "bool", "assisted": "bool", "x": "float", "y": "float",
}


def load_raw():
    return pd.read_parquet(C.PROCESSED / "shots.parquet"), pd.read_parquet(C.PROCESSED / "games.parquet")


def assert_valid(shots, games):
    missing = set(SHOT_COLUMNS) - set(shots.columns)
    assert not missing, f"shots missing columns: {sorted(missing)}"
    assert shots.duplicated(["game_id", "play_id"]).sum() == 0, "duplicate (game_id, play_id) rows"
    assert games.game_id.is_unique, "duplicate game rows"
    assert set(shots.game_id) <= set(games.game_id), "shots reference unknown games"
    cutoff = pd.Timestamp(C.DATA_CUTOFF, tz="UTC") + pd.Timedelta(days=1)
    assert (games.date < cutoff).all(), "game dated after DATA_CUTOFF"
    assert shots.type.isin(C.FG_TYPES + C.FT_TYPES).all(), f"unknown shot types: {set(shots.type) - set(C.FG_TYPES + C.FT_TYPES)}"
    xy = shots.dropna(subset=["x", "y"])
    assert xy.x.between(-1, 51).all(), "x outside court range"
    assert xy.y.between(-10, 100).all(), "y outside court range"
    assert shots.team_id.notna().all() and shots.def_team_id.notna().all(), "shots without team/defense"
    assert (shots.team_id != shots.def_team_id).all(), "team equals its own defense"
    assert shots.period.between(1, 10).all(), "implausible period"
    # parser-regression guards: ESPN has changed play-text formats before (assist wording, made/makes)
    made_fg = shots[shots.type.isin(C.FG_TYPES) & shots.made]
    rate = made_fg.groupby(made_fg.date.dt.tz_localize(None).dt.to_period("M")).assisted.mean()
    assert rate.between(0.35, 0.80).all(), f"assisted share of made FG outside [0.35, 0.80] in some month: {rate.round(2).to_dict()}"
    fg = shots[shots.type.isin(C.FG_TYPES)]
    assert fg.shooter_name.notna().mean() > 0.99, "shooter name parse rate below 99%"


def team_game_counts(shots, games):
    """Plays-derived attempts vs official box score, one row per team-game."""
    fg = shots[shots.type.isin(C.FG_TYPES)]
    ft = shots[shots.type.isin(C.FT_TYPES)]
    key = ["game_id", "team_id"]
    out = fg.groupby(key).agg(pl_fga=("made", "size"), pl_fgm=("made", "sum"), pl_3pa=("is3", "sum")).join(
        fg[fg.is3].groupby(key).made.sum().rename("pl_3pm"), how="left").join(
        ft.groupby(key).agg(pl_fta=("made", "size"), pl_ftm=("made", "sum")), how="outer").fillna(0).reset_index()
    rows = []
    for _, g in games.iterrows():
        for t in g.team_ids.split(","):
            rows.append(dict(game_id=g.game_id, team_id=t, **{k: g.get(f"{k}_{t}") for k in
                         ["box_fgm", "box_fga", "box_tpm", "box_tpa", "box_ftm", "box_fta"]}))
    box = pd.DataFrame(rows)
    tg = box.merge(out, on=key, how="left").fillna({c: 0 for c in out.columns if c.startswith("pl_")})
    for a, b in [("fga", "fga"), ("fgm", "fgm"), ("3pa", "tpa"), ("3pm", "tpm"), ("fta", "fta"), ("ftm", "ftm")]:
        tg[f"d_{a}"] = tg[f"pl_{a}"] - tg[f"box_{b}"]
    return tg


def game_table(shots, games, tg):
    """Per-game usability flags. A game is usable for location models only if it reconciles to the box
    score (FGA, FGM, 3PA, 3PM for both teams) AND >=95% of its field goals carry coordinates."""
    fg = shots[shots.type.isin(C.FG_TYPES)]
    cov = fg.groupby("game_id").apply(lambda d: d.x.notna().mean(), include_groups=False).rename("coord_coverage")
    ok = tg.groupby("game_id").apply(
        lambda d: bool(d.box_fga.notna().all() and (d.d_fga == 0).all() and (d.d_fgm == 0).all()
                       and (d.d_3pa == 0).all() and (d.d_3pm == 0).all()), include_groups=False).rename("box_ok")
    g = games[["game_id", "date", "season"]].merge(cov, on="game_id", how="left").merge(ok, on="game_id", how="left")
    g["coord_coverage"] = g.coord_coverage.fillna(0)
    g["box_ok"] = g.box_ok.fillna(False)
    g["usable"] = g.box_ok & (g.coord_coverage >= C.MIN_GAME_COORD_COVERAGE)
    return g


def audit(shots, games):
    tg = team_game_counts(shots, games)
    gt = game_table(shots, games, tg)
    fg = shots[shots.type.isin(C.FG_TYPES)]
    res = {
        "n_games": int(len(games)), "n_shooting_plays": int(len(shots)), "n_fga": int(len(fg)),
        "n_team_games": int(len(tg)),
        "box_fga_exact_match_rate": float((tg.d_fga == 0).mean()),
        "box_fgm_exact_match_rate": float((tg.d_fgm == 0).mean()),
        "box_3pa_exact_match_rate": float((tg.d_3pa == 0).mean()),
        "box_fta_exact_match_rate": float((tg.d_fta == 0).mean()),
        "box_fga_total_plays": int(tg.pl_fga.sum()), "box_fga_total_official": int(tg.box_fga.sum()),
        "games_box_ok": int(gt.box_ok.sum()), "games_usable": int(gt.usable.sum()),
        "games_excluded_box": int((~gt.box_ok).sum()),
        "games_excluded_coords": int((gt.box_ok & (gt.coord_coverage < C.MIN_GAME_COORD_COVERAGE)).sum()),
        "fga_missing_coords_overall": float(fg.x.isna().mean()),
        "fga_missing_coords_usable_games": float(fg[fg.game_id.isin(gt[gt.usable].game_id)].x.isna().mean()),
        "pts_attempted_raw_zero_fga": int((fg.points_attempted_raw.fillna(0) == 0).sum()),
        "pts_attempted_raw_zero_that_are_threes_by_text": int(((fg.points_attempted_raw.fillna(0) == 0) & fg.is3).sum()),
        "pts_attempted_3_not_text_three": int(((fg.points_attempted_raw == 3) & ~fg.text.str.contains("hree|3-pt", case=False)).sum()),
        "duplicate_game_play_ids": int(shots.duplicated(["game_id", "play_id"]).sum()),
        "duplicate_game_seq": int(shots.duplicated(["game_id", "seq"]).sum()),
        "fg_same_clock_shooter_text_other_play": int(fg.duplicated(["game_id", "period", "clock", "shooter_id", "text"]).sum()),
        "fg_same_clock_shooter_text_and_xy": int(fg.duplicated(["game_id", "period", "clock", "shooter_id", "text", "x", "y"]).sum()),
        "fga_at_y_equals_0": int((fg.y == 0).sum()), "fga_at_x_boundary_0_or_50": int(fg.x.isin([0, 50]).sum()),
        "team_games_fga_mismatch": int((tg.d_fga != 0).sum()),
        "team_games_fga_mismatch_mean_abs_diff": float(tg.loc[tg.d_fga != 0, "d_fga"].abs().mean()),
        "team_games_fga_plays_fewer_than_box": int((tg.d_fga < 0).sum()),
        "team_games_fga_plays_more_than_box": int((tg.d_fga > 0).sum()),
        "assisted_share_of_made_fg": float(fg[fg.made].assisted.mean()),
        "assisted_share_min_month": float(fg[fg.made].groupby(fg[fg.made].date.dt.tz_localize(None).dt.to_period("M")).assisted.mean().min()),
        "shooter_name_parse_rate": float(fg.shooter_name.notna().mean()),
        "latest_game_date": str(games.date.max().date()),
        "earliest_game_date": str(games.date.min().date()),
    }
    return res, tg, gt


def main():
    shots, games = load_raw()
    assert_valid(shots, games)
    res, tg, gt = audit(shots, games)
    (C.OUT / "validation").mkdir(parents=True, exist_ok=True)
    tg.to_csv(C.OUT / "validation/box_score_reconciliation.csv", index=False)
    gt.to_csv(C.OUT / "validation/game_usability.csv", index=False)
    results.update("data_validation", res)
    for k, v in res.items():
        print(f"{k:50s} {v}")


if __name__ == "__main__":
    main()
