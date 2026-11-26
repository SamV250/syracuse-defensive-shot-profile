"""Regional-efficiency scouting projection (NOT the xPts model).

Two different things live in this project and must not be conflated:
  * MODEL-BASED expected shot quality: a gradient-boosted P(make | location, type, shooter ...) -> xPts.
    Used in adjusted.py to measure effects across thousands of shots.
  * REGIONAL-EFFICIENCY projection (this module): a team's shrunk points-per-shot by court region,
    re-weighted by how Syracuse's opponents' shot mix shifts (the "tilt"). Cheap, transparent, usable
    for a single opponent with few games. backtest.py evaluates it against naive baselines.

Projection:  mix_r  = (n_r + Km * league_share_r) / (n + Km)          (shrunk shot mix)
             pps_r  = (pts_r + K * league_pps_r) / (n_r + K)          (shrunk regional points/shot)
             zmix_r = mix_r * tilt_r / sum(mix * tilt)                (mix shifted by Syracuse tilt)
             projected PPS = sum(zmix_r * pps_r),   baseline PPS = sum(mix_r * pps_r)
"""
import numpy as np
import pandas as pd

import config as C

R = C.REGIONS


def region_counts(d):
    n = d.groupby("region").size().reindex(R, fill_value=0).to_numpy(float)
    pts = d.groupby("region").pts.sum().reindex(R, fill_value=0).to_numpy(float)
    return n, pts


def league_tables(B):
    n, pts = region_counts(B)
    return n / n.sum(), pts / n, float(B.pts.sum() / len(B))  # share, pps by region, overall pps


def paired_tilt(S, B, min_base=C.MIN_BASELINE_SHOTS):
    """Point-estimate tilt: Syracuse-faced region shares / the same team-seasons' shares elsewhere,
    weighted by shots taken against Syracuse. Returns (tilt[5], n_syr_shots_used) or (None, 0)."""
    base_n = B.groupby("team_season").size()
    ok = base_n[base_n >= min_base].index
    S = S[S.team_season.isin(ok)]
    if len(S) == 0:
        return None, 0
    w = S.groupby("team_season").size()
    base_share = (B[B.team_season.isin(w.index)].groupby(["team_season", "region"]).size()
                  .unstack(fill_value=0).reindex(columns=R, fill_value=0))
    base_share = base_share.div(base_share.sum(1), axis=0)
    cf = (base_share.mul(w, axis=0).sum(0) / w.sum()).to_numpy()
    shr = S.region.value_counts(normalize=True).reindex(R, fill_value=0).to_numpy()
    return shr / cf, int(len(S))


def project(opp, tilt, league_share, league_pps_r, km=C.REGION_MIX_PRIOR, k=C.REGION_PPS_PRIOR):
    n_r, pts_r = region_counts(opp)
    return project_counts(n_r, pts_r, tilt, league_share, league_pps_r, km, k)


def project_counts(n_r, pts_r, tilt, league_share, league_pps_r, km=C.REGION_MIX_PRIOR, k=C.REGION_PPS_PRIOR):
    n = n_r.sum()
    mix = (n_r + km * league_share) / (n + km)
    pps = (pts_r + k * league_pps_r) / (n_r + k)
    z = mix * tilt
    z = z / z.sum()
    return dict(mix=mix, zmix=z, pps_r=pps, n_r=n_r, baseline_pps=float((mix * pps).sum()),
                projected_pps=float((z * pps).sum()), n=int(n))


def naive_overall_pps(opp, league_pps_overall, k=C.REGION_PPS_PRIOR):
    return float((opp.pts.sum() + k * league_pps_overall) / (len(opp) + k))
