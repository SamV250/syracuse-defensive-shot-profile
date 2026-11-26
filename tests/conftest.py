"""Synthetic data with KNOWN ground truth, so tests can check estimators against the truth."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config as C  # noqa: E402

TRUE_GEO = dict(hoop_x=25.0, hoop_y=1.6, arc_radius=22.5)
TRUE_GEO["corner_xc"] = TRUE_GEO["arc_radius"] * C.FT_CORNER_X / C.FT_ARC_RADIUS
TRUE_GEO["scale"] = TRUE_GEO["arc_radius"] / C.FT_ARC_RADIUS
TRUE_GEO["break_y"] = TRUE_GEO["hoop_y"] + float(np.sqrt(TRUE_GEO["arc_radius"] ** 2 - TRUE_GEO["corner_xc"] ** 2))
TRUE_GEO["baseline_y"] = TRUE_GEO["hoop_y"] - C.FT_HOOP_FROM_BASELINE * TRUE_GEO["scale"]


def synth_shots(n=40000, seed=0, geo=TRUE_GEO):
    """Shots whose two/three label is determined by the TRUE line; threes are taken from just behind it."""
    rng = np.random.default_rng(seed)
    hx, hy, R, C0 = geo["hoop_x"], geo["hoop_y"], geo["arc_radius"], geo["corner_xc"]
    rows = []
    while len(rows) < n:
        x = rng.uniform(0, 50)
        y = rng.uniform(-3, 30)
        dx, dy = abs(x - hx), y - hy
        corner = y <= geo["break_y"]
        beyond = dx >= C0 if corner else np.hypot(dx, dy) >= R
        if beyond and np.hypot(dx, dy) > R + 3.5:
            continue
        rows.append((np.round(x), np.round(y), beyond))
    d = pd.DataFrame(rows, columns=["x", "y", "is3"])
    d["x"] = d.x.clip(0, 50)
    return d


CAT_PTS = {"three": 3, "close_type": 2, "jumper2": 2}
CAT_FG = {"three": 0.35, "close_type": 0.60, "jumper2": 0.38}


def synth_analysis(seed=1, tilt=None, n_games=240, shots_per_game=45):
    """A league of 6 teams; every 10th game is a Syracuse game whose category mix is shifted by `tilt`
    (default: far fewer threes, more two-point jumpers). Columns mirror features.load_analysis output."""
    rng = np.random.default_rng(seed)
    cats = C.CATS
    base_p = np.array([0.40, 0.38, 0.22])
    tilt = np.array([0.6, 1.0, 1.8]) if tilt is None else np.asarray(tilt, float)
    zp = base_p * tilt / (base_p * tilt).sum()
    teams = [f"T{i}" for i in range(6)]
    rows, start = [], pd.Timestamp("2025-11-05 23:30", tz="UTC")
    for g in range(n_games):
        t1, t2 = rng.choice(teams, 2, replace=False)
        date = start + pd.Timedelta(days=int(g * 1.2))
        syr_game = g % 10 == 0
        for shooter, defender in ((t1, t2), (t2, t1)):
            p = base_p
            if syr_game:
                if shooter != t1:
                    continue
                defender, p = "183", zp
            cat = rng.choice(cats, size=shots_per_game, p=p)
            made = rng.random(shots_per_game) < np.array([CAT_FG[c] for c in cat])
            home = bool(rng.random() < 0.5)
            for c, m in zip(cat, made):
                rows.append(dict(game_id=f"g{g}", play_id=f"p{len(rows)}", date=date, season=2026 if date.month < 7 or date.year == 2025 else 2027,
                                 team_id=shooter, def_team_id=defender, is_home=home, shooter_id=f"{shooter}_{rng.integers(0, 6)}",
                                 cat=c, is3=c == "three", pts_att=CAT_PTS[c], made_i=int(m)))
    d = pd.DataFrame(rows)
    d["pts"] = d.made_i * d.pts_att
    d["vs_syr"] = d.def_team_id == C.SYRACUSE_ID
    d["team_season"] = d.team_id + "_" + d.season.astype(str)
    d["day"] = d.date.dt.tz_convert("America/New_York").dt.strftime("%Y-%m-%d")
    d["garbage"] = False
    d["x"], d["y"] = 25.0, 5.0
    d["grp"] = d.cat
    d["region"] = d.cat
    lgm = d[~d.vs_syr].groupby("cat").pts.mean()
    d["xloc"] = d.cat.map(lgm)
    d["resid"] = d.pts - d.xloc
    return d.sort_values(["date", "game_id"]).reset_index(drop=True)


@pytest.fixture(scope="session")
def shots_geo():
    return synth_shots()


@pytest.fixture(scope="session")
def league():
    return synth_analysis()
