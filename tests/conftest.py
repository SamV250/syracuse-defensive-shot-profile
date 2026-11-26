"""Synthetic data with KNOWN ground truth, so tests can check estimators against the truth."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config as C  # noqa: E402
import geometry as G  # noqa: E402

TRUE_GEO = dict(hoop_x=25.0, hoop_y=1.6, arc_radius=22.5, corner_xc=22.0)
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
        # the lower tail of three-point distances traces the line: reject 3s taken inside it (none by construction)
        # and thin out deep shots so the lower edge is dense
        d = np.hypot(dx, dy)
        if beyond and d > R + 3.5:
            continue
        rows.append((np.round(x), np.round(y), beyond))
    d = pd.DataFrame(rows, columns=["x", "y", "is3"])
    d["x"] = d.x.clip(0, 50)
    return d


def synth_analysis(seed=1, n_syr_games=24, shots_per_game=45, tilt=None):
    """A league of 6 teams x 2 seasons; Syracuse games shift the region mix by `tilt` (default: fewer corner 3s)."""
    rng = np.random.default_rng(seed)
    R = C.REGIONS
    base_p = np.array([0.33, 0.16, 0.11, 0.09, 0.31])
    tilt = np.array([1.0, 1.4, 1.0, 0.4, 1.0]) if tilt is None else np.asarray(tilt)
    zp = base_p * tilt / (base_p * tilt).sum()
    teams = [f"T{i}" for i in range(6)]
    rows, gid = [], 0
    start = pd.Timestamp("2025-11-05", tz="UTC")
    for g in range(240):
        gid += 1
        t1, t2 = rng.choice(teams, 2, replace=False)
        date = start + pd.Timedelta(days=int(g * 1.2))
        vs_syr = g % 10 < 1 or g < 0
        for shooter, defender in ((t1, t2), (t2, t1)):
            p = base_p
            if g % 10 == 0 and shooter == t1:
                shooter, defender, p = t1, "183", zp
            elif g % 10 == 0:
                continue
            reg = rng.choice(R, size=shots_per_game, p=p)
            made = rng.random(shots_per_game) < np.array([{"rim": .6, "short_two": .4, "long_two": .38, "corner3": .36, "above_break3": .34}[r] for r in reg])
            for r, m in zip(reg, made):
                is3 = r in ("corner3", "above_break3")
                rows.append(dict(game_id=f"g{gid}", play_id=f"p{len(rows)}", date=date, season=2026 if date.year == 2025 or date.month < 7 else 2027,
                                 team_id=shooter, def_team_id=defender, is_home=bool(rng.random() < .5), shooter_id=f"{shooter}_{rng.integers(0, 6)}",
                                 region=r, is3=is3, pts_att=3 if is3 else 2, made_i=int(m)))
    d = pd.DataFrame(rows)
    d["pts"] = d.made_i * d.pts_att
    d["vs_syr"] = d.def_team_id == C.SYRACUSE_ID
    d["team_season"] = d.team_id + "_" + d.season.astype(str)
    d["x"], d["y"] = 25.0, 5.0
    d["xloc"] = d.region.map({"rim": 1.2, "short_two": 0.8, "long_two": 0.75, "corner3": 1.08, "above_break3": 1.0})
    d["resid"] = d.pts - d.xloc
    return d.sort_values(["date", "game_id"]).reset_index(drop=True)


@pytest.fixture(scope="session")
def shots_geo():
    return synth_shots()


@pytest.fixture(scope="session")
def league():
    return synth_analysis()
