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


def load_analysis(write=True):
    """Returns (df, geo, game_table). df = field-goal attempts from usable games only."""
    shots, games = validate_data.load_raw()
    validate_data.assert_valid(shots, games)
    res, tg, gt = validate_data.audit(shots, games)
    fg = shots[shots.type.isin(C.FG_TYPES) & shots.game_id.isin(set(gt[gt.usable].game_id))].copy()
    n_before = len(fg)
    fg = fg[fg.x.notna() & fg.y.notna() & (fg.y < 47) & fg.shooter_id.notna()]  # y>=47: backcourt heaves
    geo = geometry.fit(fg)
    df = geometry.add_geometry(fg, geo)
    df["is3_i"] = df.is3.astype(int)
    df["pts_att"] = np.where(df.is3, 3, 2)
    df["made_i"] = df.made.astype(int)
    df["pts"] = df.made_i * df.pts_att
    df["type_code"] = df.type.map(TYPE_CODE)
    df["period"] = df.period.clip(upper=3)
    df["vs_syr"] = df.def_team_id == C.SYRACUSE_ID
    df["team_season"] = df.team_id + "_" + df.season.astype(str)
    df = df.sort_values(["date", "game_id", "seq"]).reset_index(drop=True)
    meta = dict(n_fga_usable_games=n_before, n_fga_analysis=len(df), n_dropped_backcourt_or_no_shooter=n_before - len(df))
    if write:
        C.OUT.mkdir(exist_ok=True)
        (C.OUT / "geometry.json").write_text(json.dumps(geo, indent=2))
    return df, geo, gt, meta


def game_blocks(df, n_blocks=5):
    """Chronological block id per game (equal-sized by game count) for forward-chaining validation."""
    g = df.groupby("game_id").date.min().sort_values()
    block = pd.Series(np.minimum((np.arange(len(g)) * n_blocks) // len(g), n_blocks - 1), index=g.index)
    return df.game_id.map(block)
