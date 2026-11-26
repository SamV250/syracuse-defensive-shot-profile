import numpy as np
import pandas as pd

import config as C
import geometry as G
from conftest import TRUE_GEO


def test_fit_recovers_known_court(shots_geo):
    geo = G.fit(shots_geo)
    assert abs(geo["hoop_x"] - TRUE_GEO["hoop_x"]) < 0.6
    assert abs(geo["corner_xc"] - TRUE_GEO["corner_xc"]) < 1.0
    # hoop_y / radius trade off along their sum (arc top); the sum must be recovered tightly
    assert abs((geo["hoop_y"] + geo["arc_radius"]) - (TRUE_GEO["hoop_y"] + TRUE_GEO["arc_radius"])) < 0.8
    assert abs(geo["scale"] - TRUE_GEO["scale"]) < 0.06


def test_scale_cross_check_consistent(shots_geo):
    geo = G.fit(shots_geo)
    assert abs(geo["scale_from_arc"] - geo["scale_from_corner"]) < 0.06


def test_regions_partition_and_boundaries():
    geo = TRUE_GEO
    s = geo["scale"]
    hx, hy = geo["hoop_x"], geo["hoop_y"]
    pts = pd.DataFrame([
        dict(x=hx, y=hy + 2 * s, is3=False),                       # 2 ft  -> rim
        dict(x=hx, y=hy + 7 * s, is3=False),                       # 7 ft  -> short_two
        dict(x=hx, y=hy + 14 * s, is3=False),                      # 14 ft -> long_two
        dict(x=hx + 23, y=0.0, is3=True),                          # corner three
        dict(x=hx, y=hy + geo["arc_radius"] + 1, is3=True),        # top of the key three
    ])
    out = G.add_geometry(pts, geo)
    assert out.region.tolist() == ["rim", "short_two", "long_two", "corner3", "above_break3"]
    assert out.region.isin(C.REGIONS).all()


def test_boundary_is_inclusive_at_rim_radius():
    geo = TRUE_GEO
    p = pd.DataFrame([dict(x=geo["hoop_x"], y=geo["hoop_y"] + C.RIM_RADIUS_FT * geo["scale"], is3=False)])
    assert G.add_geometry(p, geo).region.iloc[0] == "rim"


def test_classification_check_high_agreement(shots_geo):
    geo = G.fit(shots_geo)
    cc = G.classification_check(shots_geo, geo)
    # synthetic 2s are packed right up to the line (real data: ~0%), so the tolerance band classifies a few as beyond
    assert cc["agree"] > 0.95 and cc["twos_beyond_line"] < 0.06


def test_distance_is_in_feet_equivalents():
    geo = TRUE_GEO
    p = pd.DataFrame([dict(x=geo["hoop_x"], y=geo["hoop_y"] + 10 * geo["scale"], is3=False)])
    assert np.isclose(G.add_geometry(p, geo).dist_ft.iloc[0], 10.0)
