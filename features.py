"""Analysis table: validated field-goal attempts with calibrated geometry and derived columns."""
import json

import numpy as np
import pandas as pd

import config as C
import geometry
import validate_data

TYPE_CODE = {"DunkShot": 0, "JumpShot": 1, "LayUpShot": 2, "TipShot": 3}
LOC = ["dist_ft", "angle", "xc_ft", "x", "y", "corner3", "is3_i", "type_code", "period"]
FULL = LOC + ["shooter_rate"]
# Outcome-dependent columns that must never be model inputs (they exist only because the shot was made):
FORBIDDEN_FEATURES = {"assisted", "made", "made_i", "pts", "resid", "xloc", "xfull", "margin", "garbage"}
# Pre-specified "garbage time": second half and (|margin| >= 20 with <= 10:00 left, or >= 15 with <= 5:00 left)
GARBAGE_RULES = ((20, 600), (15, 300))


def seconds_left(clock, period):
    m, s = clock.split(":")
    secs = int(m) * 60 + float(s)
    return secs + (1200 if period == 1 else 0)


def add_game_state(df):
    own = np.where(df.is_home, df.home_score, df.away_score)
    opp = np.where(df.is_home, df.away_score, df.home_score)
    df["margin"] = (own - np.where(df.made, df.pts_att, 0)) - opp           # shooter margin BEFORE the shot
    df["secs_left"] = [seconds_left(c, p) for c, p in zip(df.clock, df.period_raw)]
    am = df.margin.abs()
    df["garbage"] = (df.period_raw == 2) & (((am >= 20) & (df.secs_left <= 600)) | ((am >= 15) & (df.secs_left <= 300)))
    return df


def relabel(df, geo):
    """Recompute every geometry-derived column (dist_ft, angle, xc_ft, corner3, region) with `geo`.
    Used to refit geometry on training data only in prospective validation."""
    return geometry.add_geometry(df, geo)


def load_analysis(write=True, geo=None):
    """Returns (df, geo, game_table, meta). df = field-goal attempts from usable games only.
    `geo` overrides the fitted geometry (sensitivity analyses)."""
    shots, games = validate_data.load_raw()
    validate_data.assert_valid(shots, games)
    res, tg, gt = validate_data.audit(shots, games)
    fg = shots[shots.type.isin(C.FG_TYPES) & shots.game_id.isin(set(gt[gt.usable].game_id))].copy()
    n_before = len(fg)
    fg = fg[fg.x.notna() & fg.y.notna() & (fg.y < 47) & fg.shooter_id.notna()]  # y>=47: backcourt heaves
    fg["xy_valid"] = fg.game_id.isin(set(gt[gt.usable_xy].game_id))   # venue passes the coordinate-validity gate
    fitted = geometry.fit(fg[fg.xy_valid])
    geo = fitted if geo is None else geo
    df = geometry.add_geometry(fg, geo)
    # location-derived columns are meaningless where coordinates are not comparable: blank them so they cannot be used by accident
    df.loc[~df.xy_valid, ["dist_ft", "angle", "xc_ft", "corner3"]] = np.nan
    df["region"] = df.region.where(df.xy_valid, np.nan)
    df["cat"] = np.select([df.is3, df.type.isin(["LayUpShot", "DunkShot", "TipShot"])], ["three", "close_type"], default="jumper2")
    df["is3_i"] = df.is3.astype(int)
    df["pts_att"] = np.where(df.is3, 3, 2)
    df["made_i"] = df.made.astype(int)
    df["pts"] = df.made_i * df.pts_att
    df["type_code"] = df.type.map(TYPE_CODE)
    df["period_raw"] = df.period
    df["period"] = df.period.clip(upper=3)
    df["vs_syr"] = df.def_team_id == C.SYRACUSE_ID
    df["team_season"] = df.team_id + "_" + df.season.astype(str)
    df["day"] = df.date.dt.tz_convert("America/New_York").dt.strftime("%Y-%m-%d")  # US calendar day of tip-off
    df = add_game_state(df)
    df = df.sort_values(["date", "game_id", "seq"]).reset_index(drop=True)
    meta = dict(n_fga_usable_games=n_before, n_fga_analysis=len(df), n_dropped_backcourt_or_no_shooter=n_before - len(df),
                n_fga_xy_valid=int(df.xy_valid.sum()), n_fga_xy_invalid_venue=int((~df.xy_valid).sum()))
    if write:
        C.OUT.mkdir(exist_ok=True)
        (C.OUT / "geometry.json").write_text(json.dumps(fitted, indent=2))
    return df, geo, gt, meta


def game_blocks(df, n_blocks=5):
    """Chronological block id per game for forward-chaining validation. Blocks are cut on CALENDAR DAYS,
    so games played on the same day always share a block (no same-day train/test split)."""
    g = df.groupby("game_id").agg(day=("day", "min")).sort_values("day")
    days = g.day.unique()
    per_day = g.groupby("day").size().reindex(days)
    cum = per_day.cumsum() - per_day              # games strictly before each day
    day_block = np.minimum((cum.to_numpy() * n_blocks) // len(g), n_blocks - 1)
    day_to_block = dict(zip(days, day_block))
    return df.day.map(day_to_block)
