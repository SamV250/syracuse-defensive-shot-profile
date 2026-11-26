"""Validate court geometry and shot classification. Writes results.json["geometry_validation"] and
outputs/validation/geometry_checks.csv.

Checks (each recorded with its actual value; failures are reported, not hidden):
  * fit stability: refit hoop / arc / corner by season and by calendar half; parameters should agree
  * scale cross-check: arc-derived vs corner-line-derived units-per-foot
  * 3PT line vs ESPN's two/three label (in-sample consistency, see geometry.classification_check)
  * shot type plausibility: dunks/tips close to the rim, layups short, jumpers not at the rim
  * edge effects: attempts beyond the fitted baseline / sidelines, integer-grid clamping
  * rim anchor: median location of made dunks vs fitted hoop
"""
import numpy as np
import pandas as pd

import config as C
import features as F
import geometry as G
import results


def main():
    df, geo, gt, meta = F.load_analysis()
    d = df[df.xy_valid]
    rows = []

    def add(check, value, expectation, ok):
        rows.append(dict(check=check, value=value, expectation=expectation, passed=bool(ok)))

    # fit stability
    stab = {}
    for name, sub in [(C.SEASON_LABEL[s], d[d.season == s]) for s in C.SEASONS] + [
            ("first half", d[d.date < d.date.median()]), ("second half", d[d.date >= d.date.median()])]:
        g = G.fit(sub)
        stab[name] = {k: round(float(g[k]), 3) for k in ("hoop_y", "arc_radius", "corner_xc_measured", "scale_from_arc", "scale_from_corner")}
        stab[name]["n_fga"] = int(len(sub))
    # monthly refits (months with enough shots): hoop_y and R trade off along hoop_y + R ~ const (arc top)
    monthly = {}
    for per, sub in d.groupby(d.date.dt.tz_localize(None).dt.to_period("M")):
        if len(sub) >= 20000:
            g = G.fit(sub)
            monthly[str(per)] = {k: round(float(g[k]), 3) for k in ("hoop_y", "arc_radius", "corner_xc_measured")}
            monthly[str(per)]["n_fga"] = int(len(sub))
    stab["monthly"] = monthly
    by_season = [v for k, v in stab.items() if k in {C.SEASON_LABEL[s] for s in C.SEASONS}]
    hy_s = [v["hoop_y"] for v in by_season]
    rr_s = [v["arc_radius"] for v in by_season]
    allfits = by_season + [stab["first half"], stab["second half"]] + list(monthly.values())
    hy = [v["hoop_y"] for v in allfits]
    rr = [v["arc_radius"] for v in allfits]
    top = [v["hoop_y"] + v["arc_radius"] for v in allfits]
    add("fit stability: hoop_y range across the two seasons", float(np.ptp(hy_s)), "<= 0.3 units", np.ptp(hy_s) <= 0.3)
    add("fit stability: arc radius range across the two seasons", float(np.ptp(rr_s)), "<= 0.3 units", np.ptp(rr_s) <= 0.3)
    add("fit stability: hoop_y range across seasons, halves AND months", float(np.ptp(hy)), "<= 0.3 units", np.ptp(hy) <= 0.3)
    add("fit stability: arc radius range across seasons, halves AND months", float(np.ptp(rr)), "<= 0.3 units", np.ptp(rr) <= 0.3)
    add("fit stability: arc TOP (hoop_y + radius) range across all refits", float(np.ptp(top)), "<= 0.3 units", np.ptp(top) <= 0.3)
    add("scale cross-check |arc - corner| (units/ft)", abs(geo["scale_from_arc"] - geo["scale_from_corner"]), "<= 0.03",
        abs(geo["scale_from_arc"] - geo["scale_from_corner"]) <= 0.03)
    add("fitted scale vs 1.0 (coordinates ~ feet)", geo["scale"], "within 0.9-1.1", 0.9 <= geo["scale"] <= 1.1)
    add("measured corner line vs rulebook-derived corner line (units; integer grid = +/-0.5)",
        abs(geo["corner_xc_measured"] - geo["corner_xc"]), "<= 0.7", abs(geo["corner_xc_measured"] - geo["corner_xc"]) <= 0.7)
    add("fitted baseline_y vs min observed y", geo["baseline_y"], "min y within 2 units of baseline", abs(d.y.min() - geo["baseline_y"]) <= 2.0)

    cc = G.classification_check(d, geo)
    add("two/three label agrees with fitted line (all FGA)", cc["agree"], ">= 0.98", cc["agree"] >= 0.98)
    add("labelled 3PA inside fitted line", cc["threes_inside_line"], "<= 0.02", cc["threes_inside_line"] <= 0.02)
    add("labelled 2PA beyond fitted line", cc["twos_beyond_line"], "<= 0.005", cc["twos_beyond_line"] <= 0.005)
    # out-of-sample: fit on 2025-26 only, classify 2026-27
    g1 = G.fit(d[d.season == C.SEASONS[0]])
    cc2 = G.classification_check(d[d.season == C.SEASONS[1]], g1)
    add("label agreement, line fitted on 2025-26 applied to 2026-27", cc2["agree"], ">= 0.98", cc2["agree"] >= 0.98)

    # shot type plausibility
    dunk, tip, lay, jump = (d[d.type == t] for t in ("DunkShot", "TipShot", "LayUpShot", "JumpShot"))
    add("dunks beyond 6 ft", float((dunk.dist_ft > 6).mean()), "<= 0.05", (dunk.dist_ft > 6).mean() <= 0.05)
    add("tip shots beyond 6 ft", float((tip.dist_ft > 6).mean()), "<= 0.05", (tip.dist_ft > 6).mean() <= 0.05)
    add("layups beyond 10 ft", float((lay.dist_ft > 10).mean()), "<= 0.03", (lay.dist_ft > 10).mean() <= 0.03)
    add("jump shots inside 2 ft", float((jump.dist_ft < 2).mean()), "<= 0.03", (jump.dist_ft < 2).mean() <= 0.03)
    made_dunk = dunk[dunk.made]
    off = float(np.hypot(made_dunk.x.median() - geo["hoop_x"], (made_dunk.y.median() - geo["hoop_y"])) / geo["scale"])
    add("median made-dunk location vs fitted hoop (ft)", off, "<= 1.5 ft", off <= 1.5)

    # edge effects / clamping
    add("FGA beyond fitted baseline (y < baseline - 0.5)", float((d.y < geo["baseline_y"] - 0.5).mean()), "<= 0.005", (d.y < geo["baseline_y"] - 0.5).mean() <= 0.005)
    add("FGA at x boundary (0 or 50)", float(d.x.isin([0, 50]).mean()), "<= 0.002", d.x.isin([0, 50]).mean() <= 0.002)
    add("FGA at y==0 (integer-grid bin, not clamping)", float((d.y == 0).mean()), "informational", True)
    add("FGA excluded as backcourt (y >= 47) or no shooter", meta["n_dropped_backcourt_or_no_shooter"], "informational", True)

    # region sanity
    reg = d.region.value_counts(normalize=True).reindex(C.REGIONS)
    add("every region has >= 3% of FGA", float(reg.min()), ">= 0.03", reg.min() >= 0.03)

    # impact test: do perturbed geometries (within the observed refit spread) change the Syracuse tilts?
    import scouting as SC
    R = C.REGIONS
    base_t, _ = SC.paired_tilt(d[d.vs_syr], d[~d.vs_syr], col="region", groups=R)
    alts = {"hoop_y +0.55": dict(hoop_y=geo["hoop_y"] + 0.55), "hoop_y -0.55": dict(hoop_y=geo["hoop_y"] - 0.55),
            "scale 0.97": dict(scale=0.97), "scale 1.05": dict(scale=1.05)}
    impact = {}
    for name, ov in alts.items():
        g2 = {**geo, **ov}
        g2["break_y"] = g2["hoop_y"] + float(np.sqrt(max(g2["arc_radius"] ** 2 - g2["corner_xc"] ** 2, 0)))
        d2 = G.add_geometry(d, g2)
        t2, _ = SC.paired_tilt(d2[d2.vs_syr], d2[~d2.vs_syr], col="region", groups=R)
        impact[name] = {r: round(float(t2[i]), 3) for i, r in enumerate(R)}
    worst = max(abs(impact[n][r] - base_t[i]) for n in impact for i, r in enumerate(R))
    add("max change in any region tilt under perturbed geometry", float(worst), "<= 0.10", worst <= 0.10)
    stab["tilt_under_perturbed_geometry"] = dict(base={r: round(float(base_t[i]), 3) for i, r in enumerate(R)}, **impact)

    chk = pd.DataFrame(rows)
    (C.OUT / "validation").mkdir(parents=True, exist_ok=True)
    chk.to_csv(C.OUT / "validation/geometry_checks.csv", index=False)
    print(chk.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    results.update("geometry_validation", dict(
        geometry=geo, stability=stab, classification=cc, classification_out_of_sample=cc2, region_share=reg.to_dict(),
        n_checks=int(len(chk)), n_failed=int((~chk.passed).sum()), failed=chk[~chk.passed].check.tolist(),
        checks=chk.to_dict("records"), fga_analysis=int(len(d)), **{k: v for k, v in meta.items()}))


if __name__ == "__main__":
    main()
