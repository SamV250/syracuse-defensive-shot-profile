"""Court geometry for ESPN shot coordinates, calibrated from the data rather than assumed.

ESPN's (x, y) are half-court integer coordinates whose units are NOT exactly feet and whose origin
is not exactly the baseline. We therefore fit, from three-point attempts only:

  hoop_x      : mean of the left/right corner-three medians (symmetry)
  corner_xc   : lower-5th-percentile |x - hoop_x| of corner threes (y near the baseline)
  hoop_y, R   : centre/radius of the three-point arc, chosen so the lower edge of above-break
                three-point attempt distances is constant across angle bins (shots are taken from
                behind the line, so the lower 5th percentile traces the line)
  scale       : coordinate units per foot, from R / 22.146 ft  (cross-checked with corner_xc / 21.667 ft)

Everything downstream (distance, regions) is expressed in feet-equivalents using this scale.
`fit` is deterministic; its output is stored in outputs/geometry.json and tested on synthetic courts.
"""
import numpy as np
import pandas as pd

import config as C

ANGLE_BINS = np.arange(-80, 81, 10)


def fit(df, lower_q=0.05, min_bin=150):
    d = df[df.is3 & df.x.notna() & df.y.notna() & (df.y < 47)]
    left = d[(d.y <= 3) & (d.x < 25)].x.median()
    right = d[(d.y <= 3) & (d.x > 25)].x.median()
    hoop_x = float((left + right) / 2)
    xc = (d.x - hoop_x).abs()
    corner_xc = float(xc[d.y <= 3].quantile(lower_q))  # lower edge: shots are taken from behind the line
    above = d[d.y >= 11]
    best = None
    for hy in np.arange(-2.0, 5.01, 0.05):
        dist = np.hypot(above.x - hoop_x, above.y - hy)
        ang = np.degrees(np.arctan2(above.x - hoop_x, above.y - hy))
        g = pd.Series(dist.to_numpy()).groupby(pd.cut(ang.to_numpy(), ANGLE_BINS), observed=True)
        q = g.quantile(lower_q)[g.size() >= min_bin]
        if len(q) < 8:
            continue
        score = float(q.std())
        if best is None or score < best[0]:
            best = (score, float(hy), float(q.median()))
    score, hoop_y, radius = best
    geo = dict(hoop_x=hoop_x, hoop_y=hoop_y, arc_radius=radius, corner_xc=corner_xc,
               scale_from_arc=radius / C.FT_ARC_RADIUS, scale_from_corner=corner_xc / C.FT_CORNER_X,
               fit_arc_edge_std=score)
    geo["scale"] = geo["scale_from_arc"]
    geo["break_y"] = hoop_y + float(np.sqrt(max(radius ** 2 - corner_xc ** 2, 0)))
    geo["baseline_y"] = hoop_y - C.FT_HOOP_FROM_BASELINE * geo["scale"]
    return geo


def add_geometry(df, geo):
    """Adds dist_ft, angle, xc_ft, corner3 and region (rim/short_two/long_two/corner3/above_break3)."""
    df = df.copy()
    dx, dy = df.x - geo["hoop_x"], df.y - geo["hoop_y"]
    s = geo["scale"]
    df["dist_ft"] = np.hypot(dx, dy) / s
    df["angle"] = np.degrees(np.arctan2(np.abs(dx), dy.clip(lower=0.01)))
    df["xc_ft"] = dx.abs() / s
    df["corner3"] = (df.is3 & (df.y <= geo["break_y"])).astype(int)
    two = ~df.is3
    df["region"] = np.select(
        [df.is3 & (df.corner3 == 1), df.is3, two & (df.dist_ft <= C.RIM_RADIUS_FT),
         two & (df.dist_ft <= C.SHORT_TWO_RADIUS_FT)],
        ["corner3", "above_break3", "rim", "short_two"], default="long_two")
    return df


def beyond_arc(df, geo):
    """Geometric three-point prediction (for classification checks only)."""
    dx, dy = df.x - geo["hoop_x"], df.y - geo["hoop_y"]
    corner = df.y <= geo["break_y"]
    return np.where(corner, dx.abs() >= geo["corner_xc"] - 0.5, np.hypot(dx, dy) >= geo["arc_radius"] - 0.5)


def classification_check(df, geo):
    """Agreement between ESPN's two/three label and the fitted line (in-sample: the line was fitted on
    the three-point labels, so this is a consistency check, not independent validation)."""
    b = beyond_arc(df, geo)
    return dict(
        n=int(len(df)),
        agree=float((b == df.is3).mean()),
        threes_inside_line=float((~b[df.is3.to_numpy()]).mean()),
        twos_beyond_line=float(b[~df.is3.to_numpy()].mean()),
    )
