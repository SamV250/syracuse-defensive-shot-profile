"""Category-based scouting projection (NOT the xPts model).

Two different things live in this project and must not be conflated:
  * MODEL-BASED expected shot quality: a gradient-boosted P(make | location, type, shooter ...) -> xPts. Uses x,y,
    so it is only valid for coordinate-valid venues; reported for an opponent's own games, never as a Syracuse effect.
  * CATEGORY-EFFICIENCY projection (this module): a team's shrunk points per FGA in each coordinate-free shot
    category (three / layup-dunk-tip / two-point jump shot), re-weighted by how Syracuse's opponents' category mix
    shifts (the "tilt"). Transparent, works for one opponent with few games, valid at every venue.
    backtest.py evaluates it against naive baselines.

Everything is points per FIELD-GOAL ATTEMPT (free throws, turnovers and rebounds are not included), NOT per possession.

Projection:  mix_c  = (n_c + Km * league_share_c) / (n + Km)          (shrunk shot mix)
             pps_c  = (pts_c + K * league_pps_c) / (n_c + K)          (shrunk points per attempt in category c)
             zmix_c = mix_c * tilt_c / sum(mix * tilt)                (mix shifted by Syracuse tilt)
             projected = sum(zmix_c * pps_c),   baseline = sum(mix_c * pps_c)
The projection changes only the MIX; it deliberately does not apply Syracuse's two-point-jump-shot making effect
(see README: that is a separate, supported finding, shown on the report as context, not folded into the number).
"""
import numpy as np

import config as C

G = C.CATS


def group_counts(d, col="cat", groups=G):
    n = d.groupby(col).size().reindex(groups, fill_value=0).to_numpy(float)
    pts = d.groupby(col).pts.sum().reindex(groups, fill_value=0).to_numpy(float)
    return n, pts


def league_tables(B, col="cat", groups=G):
    n, pts = group_counts(B, col, groups)
    return n / n.sum(), pts / n, float(B.pts.sum() / len(B))  # share, points per FGA by category, overall


def paired_tilt(S, B, min_base=C.MIN_BASELINE_SHOTS, col="cat", groups=G):
    """Point-estimate tilt: Syracuse-faced category shares / the same team-seasons' shares elsewhere,
    weighted by shots taken against Syracuse. Returns (tilt[k], n_syr_shots_used) or (None, 0)."""
    base_n = B.groupby("team_season").size()
    ok = base_n[base_n >= min_base].index
    S = S[S.team_season.isin(ok)]
    if len(S) == 0:
        return None, 0
    w = S.groupby("team_season").size()
    base_share = (B[B.team_season.isin(w.index)].groupby(["team_season", col]).size()
                  .unstack(fill_value=0).reindex(columns=groups, fill_value=0))
    base_share = base_share.div(base_share.sum(1), axis=0)
    cf = (base_share.mul(w, axis=0).sum(0) / w.sum()).to_numpy()
    shr = S[col].value_counts(normalize=True).reindex(groups, fill_value=0).to_numpy()
    return shr / cf, int(len(S))


def project(opp, tilt, league_share, league_pps, col="cat", groups=G, km=C.REGION_MIX_PRIOR, k=C.REGION_PPS_PRIOR):
    n_c, pts_c = group_counts(opp, col, groups)
    return project_counts(n_c, pts_c, tilt, league_share, league_pps, km, k)


def project_counts(n_c, pts_c, tilt, league_share, league_pps, km=C.REGION_MIX_PRIOR, k=C.REGION_PPS_PRIOR):
    n = n_c.sum()
    mix = (n_c + km * league_share) / (n + km)
    pps = (pts_c + k * league_pps) / (n_c + k)
    z = mix * tilt
    z = z / z.sum()
    return dict(mix=mix, zmix=z, pps_r=pps, n_r=n_c, baseline_pps=float((mix * pps).sum()),
                projected_pps=float((z * pps).sum()), n=int(n))


def naive_overall_pps(opp, league_pps_overall, k=C.REGION_PPS_PRIOR):
    return float((opp.pts.sum() + k * league_pps_overall) / (len(opp) + k))
