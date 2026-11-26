"""Two-page opponent scouting report: Syracuse defensive shot profile vs. an upcoming opponent.

Page 1  regional-efficiency projection (opponent mix x Syracuse tilt), shot chart on calibrated court
Page 2  model-based shot quality (separate quantity), backtest evidence, data-derived observations,
        film-review questions, similar past Syracuse opponents, method & limits

Requires the pipeline to have been run (adjusted.py writes the tilt + joint bootstrap draws).
Usage: python3 report.py <espn_team_id> [<espn_team_id> ...]       e.g. python3 report.py 201 150
"""
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Arc, Circle, Rectangle
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

import config as C
import features as F
import ingest
import results
import scouting as SC
import validate_data

R = C.REGIONS
COLOR = {"rim": "#0072B2", "short_two": "#E69F00", "long_two": "#009E73", "corner3": "#CC79A7", "above_break3": "#D55E00"}
SHORT = {"rim": "Rim", "short_two": "Short 2", "long_two": "Long 2", "corner3": "Corner 3", "above_break3": "Above-brk 3"}
INK, MUTED, ACCENT = "#1f2a44", "#555555", "#C2410C"


def load_context():
    df, geo, gt, meta = F.load_analysis(write=False)
    sc = pd.read_parquet(C.PROCESSED / "scored_shots.parquet")
    df = df.merge(sc, on=["game_id", "play_id"], how="left")
    eff = pd.read_csv(C.OUT / "adjusted_effects.csv").iloc[0]
    draws = pd.read_csv(C.OUT / "adjusted_tilt_draws.csv")
    return df, geo, gt, eff, draws, results.load()


def team_name(tid):
    d = ingest.get(f"{C.ESPN_BASE}/teams/{tid}")
    return d["team"]["displayName"] if d else C.ACC.get(str(tid), f"Team {tid}")


def draw_court(ax, geo):
    s, hx, hy, by = geo["scale"], geo["hoop_x"], geo["hoop_y"], geo["baseline_y"]
    ax.add_patch(Rectangle((hx - 25 * s, by), 50 * s, 47 * s, fill=False, lw=1.0, ec="#777777"))
    # lane (12 ft wide, free-throw line 19 ft from baseline) and free-throw circle: nominal NCAA dimensions at the fitted scale
    ax.add_patch(Rectangle((hx - 6 * s, by), 12 * s, 19 * s, fill=False, lw=0.8, ec="#999999"))
    ax.add_patch(Arc((hx, by + 19 * s), 12 * s, 12 * s, theta1=0, theta2=180, lw=0.8, ec="#999999"))
    ax.add_patch(Circle((hx, hy), 0.75 * s, fill=False, lw=1.2, ec="#C2410C"))
    ax.plot([hx - 3 * s, hx + 3 * s], [by + 4 * s, by + 4 * s], lw=1.2, color="#777777")  # backboard
    # three-point line from the fitted geometry
    R3, cx, byk = geo["arc_radius"], geo["corner_xc"], geo["break_y"]
    th = np.degrees(np.arctan2(byk - hy, cx))
    ax.add_patch(Arc((hx, hy), 2 * R3, 2 * R3, theta1=th, theta2=180 - th, lw=1.0, ec="#444444"))
    for sx in (-1, 1):
        ax.plot([hx + sx * cx] * 2, [by, byk], lw=1.0, color="#444444")
    # region boundaries used by the classifier
    for rad_ft in (C.RIM_RADIUS_FT, C.SHORT_TWO_RADIUS_FT):
        ax.add_patch(Arc((hx, hy), 2 * rad_ft * s, 2 * rad_ft * s, theta1=0, theta2=180, lw=0.7, ec="#aaaaaa", ls="--"))
    ax.set_xlim(hx - 25 * s - 1, hx + 25 * s + 1)
    ax.set_ylim(by - 2.5, by + 36 * s)
    ax.set_aspect("equal")
    ax.axis("off")


def make_chart(opp, geo, mix, zmix, zlo, zhi, path):
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.6, 3.1), gridspec_kw={"width_ratios": [1, 1.2]})
    draw_court(a, geo)
    for r in R:
        d = opp[opp.region == r]
        a.scatter(d[d.made_i == 0].x, d[d.made_i == 0].y, s=9, facecolors="none", edgecolors=COLOR[r], linewidths=0.6, alpha=0.8)
        a.scatter(d[d.made_i == 1].x, d[d.made_i == 1].y, s=9, c=COLOR[r], linewidths=0, alpha=0.9)
    a.set_title(f"Their {len(opp)} FGA (filled = make, hollow = miss)", fontsize=8.5)
    idx = np.arange(len(R))
    b.bar(idx - 0.2, mix * 100, 0.4, color="#9aa5b1", label="Their normal mix")
    b.bar(idx + 0.2, zmix * 100, 0.4, color=ACCENT, label="Projected vs Syracuse",
          yerr=[(zmix - zlo) * 100, (zhi - zmix) * 100], error_kw=dict(lw=0.8, capsize=2))
    b.set_xticks(idx)
    b.set_xticklabels([SHORT[r] for r in R], fontsize=7)
    b.set_ylabel("% of FGA", fontsize=8)
    b.tick_params(axis="y", labelsize=7)
    b.spines[["top", "right"]].set_visible(False)
    b.legend(fontsize=7, frameon=False)
    b.set_title("Shot mix: normal vs projected (95% interval)", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(path, dpi=220)
    plt.close(fig)


def project_with_uncertainty(opp, tilt_pt, draws, league_share, league_pps_r, rng):
    """Joint draws: each iteration pairs one complete draw of the 5 tilts with a resample of the opponent's games."""
    T = draws[[f"tilt_{r}" for r in R]].to_numpy()
    gc = [SC.region_counts(g) for _, g in opp.groupby("game_id")]
    pt = SC.project_counts(*SC.region_counts(opp), tilt_pt, league_share, league_pps_r)
    delta, zshare = np.empty(len(T)), np.empty((len(T), len(R)))
    for b in range(len(T)):
        i = rng.integers(0, len(gc), len(gc))
        pr = SC.project_counts(sum(gc[j][0] for j in i), sum(gc[j][1] for j in i), T[b], league_share, league_pps_r)
        delta[b] = pr["projected_pps"] - pr["baseline_pps"]
        zshare[b] = pr["zmix"]
    return pt, delta, zshare


def similar_opponents(df, opp_mix, exclude_team, k=3):
    """Past Syracuse opponents whose normal (non-Syracuse) shot mix is closest to this opponent's."""
    base = df[~df.vs_syr & df.team_season.isin(set(df[df.vs_syr].team_season))]
    base = base[base.team_id != exclude_team]
    mix = base.groupby(["team_season", "region"]).size().unstack(fill_value=0).reindex(columns=R, fill_value=0)
    n = mix.sum(1)
    mix = mix[n >= C.MIN_BASELINE_SHOTS].div(n[n >= C.MIN_BASELINE_SHOTS], axis=0)
    dist = (mix - opp_mix).abs().sum(1).sort_values().head(k)
    rows = []
    for ts, dd in dist.items():
        b = df[(df.team_season == ts) & ~df.vs_syr]
        for gid, g in df[(df.team_season == ts) & df.vs_syr].groupby("game_id"):
            rows.append(dict(team_season=ts, l1=dd, date=g.date.iloc[0].date(), n=len(g),
                             pps=g.pts.mean(), base_pps=b.pts.mean(),
                             corner=(g.region == "corner3").mean(), base_corner=(b.region == "corner3").mean(),
                             short=(g.region == "short_two").mean(), base_short=(b.region == "short_two").mean()))
    return pd.DataFrame(rows)


def build(tid, ctx, rng):
    df, geo, gt, eff, draws, res = ctx
    season = max(C.SEASONS)
    name = team_name(tid)
    B = df[~df.vs_syr]
    opp = df[(df.team_id == str(tid)) & ~df.vs_syr & (df.season == season)]
    if opp.game_id.nunique() < 3 or len(opp) < C.BACKTEST_MIN_OPP_PRIOR_FGA:
        raise SystemExit(f"{name}: only {opp.game_id.nunique()} usable games / {len(opp)} FGA this season; not enough for a report.")
    league_share, league_pps_r, lg = SC.league_tables(B)
    tilt = np.array([eff[f"tilt_{r}"] for r in R])
    tlo = np.array([eff[f"tilt_{r}_lo"] for r in R])
    thi = np.array([eff[f"tilt_{r}_hi"] for r in R])
    pt, delta, zshare = project_with_uncertainty(opp, tilt, draws, league_share, league_pps_r, rng)
    d_lo, d_hi = np.percentile(delta, [2.5, 97.5])
    z_lo, z_hi = np.percentile(zshare, [2.5, 97.5], axis=0)
    d_pt = pt["projected_pps"] - pt["baseline_pps"]
    chart = C.OUT / f"_chart_{tid}.png"
    make_chart(opp, geo, pt["mix"], pt["zmix"], z_lo, z_hi, chart)

    n_r, pts_r = SC.region_counts(opp)
    games_used = opp.game_id.nunique()

    # ---- model-based shot quality (separate from the projection) ----
    xr = opp.groupby("region").xfull.mean().reindex(R)
    ar = opp.groupby("region").pts.mean().reindex(R)
    lr = B.groupby("region").xfull.mean().reindex(R)
    gres = opp.assign(r=opp.pts - opp.xfull).groupby("game_id").r.agg(["sum", "size"])
    bs = [gres.iloc[rng.integers(0, len(gres), len(gres))] for _ in range(2000)]
    res_ci = np.percentile([b["sum"].sum() / b["size"].sum() for b in bs], [2.5, 97.5])

    # ---- observations (facts only) ----
    pos = {r: i for i, r in enumerate(R)}
    share = n_r / n_r.sum()
    obs = [f"Three-point attempts are {opp.is3.mean()*100:.0f}% of their FGA (league {B.is3.mean()*100:.0f}%)."]
    c = pos["corner3"]
    obs.append(f"Corner 3s: {int(n_r[c])} attempts = {share[c]*100:.1f}% of FGA (league {league_share[c]*100:.1f}%), "
               f"{pts_r[c]/max(n_r[c],1):.2f} pts/att. Syracuse's opponents take {tilt[c]:.2f}x their usual corner share "
               f"(95% CI {tlo[c]:.2f}-{thi[c]:.2f}).")
    s2 = pos["short_two"]
    obs.append(f"Short non-rim 2s (4-10 ft): {int(n_r[s2])} attempts = {share[s2]*100:.1f}% of FGA (league {league_share[s2]*100:.1f}%), "
               f"{pts_r[s2]/max(n_r[s2],1):.2f} pts/att vs league {league_pps_r[s2]:.2f}. Opponents take {tilt[s2]:.2f}x their usual share "
               f"against Syracuse (CI {tlo[s2]:.2f}-{thi[s2]:.2f}).")
    ri = pos["rim"]
    rim_o, rim_b = opp[opp.region == "rim"], B[B.region == "rim"]
    obs.append(f"At the rim: {share[ri]*100:.1f}% of FGA, {pts_r[ri]/max(n_r[ri],1):.2f} pts/att; "
               f"{rim_o.assisted.mean()*100:.0f}% of their rim FGA are assisted (league {rim_b.assisted.mean()*100:.0f}%).")
    top = (opp.groupby("shooter_name").agg(fga=("pts", "size"), three=("is3", "mean"), rim=("region", lambda s: (s == "rim").mean()))
           .sort_values("fga", ascending=False).head(3))
    obs.append("Highest-volume shooters: " + "; ".join(
        f"{n} ({int(row.fga)} FGA, {int(row.fga)/len(opp)*100:.0f}% of team; {row.three*100:.0f}% threes, {row.rim*100:.0f}% rim)"
        for n, row in top.iterrows()) + ".")

    sim = similar_opponents(df, pt["mix"], str(tid))
    films = [
        f"What actions generate their {int(n_r[c])} corner attempts (transition, drive-and-kick, post kick-outs, set plays)? Tag the source on each clip.",
        f"Of their {int(n_r[s2])} short non-rim 2s, how many are drives, floaters, post-ups or cuts, and who takes them?",
        f"{top.index[0]} takes {top.fga.iloc[0]/len(opp)*100:.0f}% of their FGA: how are those attempts created, and how does the shot profile change "
        f"when {top.index[0].split()[0]} is off the floor? (Lineup data is not in this dataset.)",
        "Which of their attempts come early in the shot clock? Shot-clock and possession-type tags are not available here; verify on film.",
        "In the prior Syracuse games listed below, what did the film show about how those teams' corner and short-2 looks were created or prevented?",
    ]

    # ---- PDF ----
    out = C.OUT / f"scouting_{name.split()[0].lower()}.pdf"
    st = dict(
        h1=ParagraphStyle("h1", fontName="Helvetica-Bold", fontSize=15, leading=18, textColor=colors.HexColor(INK)),
        sub=ParagraphStyle("sub", fontName="Helvetica", fontSize=7.8, leading=10, textColor=colors.HexColor(MUTED)),
        h2=ParagraphStyle("h2", fontName="Helvetica-Bold", fontSize=9.6, leading=12, spaceBefore=7, spaceAfter=2, textColor=colors.HexColor(INK)),
        body=ParagraphStyle("b", fontName="Helvetica", fontSize=8.2, leading=10.8),
        bul=ParagraphStyle("bu", fontName="Helvetica", fontSize=8.2, leading=10.8, leftIndent=12, bulletIndent=0, spaceAfter=1.5),
        small=ParagraphStyle("s", fontName="Helvetica", fontSize=6.7, leading=8.4, textColor=colors.HexColor(MUTED)),
    )
    bt = res["backtest"]["primary (all prior games)"]
    pb = bt["paired"]

    def footer(canvas, doc):
        canvas.saveState()
        canvas.setFont("Helvetica", 6.5)
        canvas.setFillColor(colors.HexColor(MUTED))
        canvas.drawString(0.6 * inch, 0.32 * inch, f"Independent analysis from public ESPN data through {C.DATA_CUTOFF}. Not affiliated with Syracuse University or ESPN.")
        canvas.drawRightString(7.9 * inch, 0.32 * inch, f"Page {doc.page}")
        canvas.restoreState()

    doc = SimpleDocTemplate(str(out), pagesize=letter, leftMargin=0.6 * inch, rightMargin=0.6 * inch,
                            topMargin=0.5 * inch, bottomMargin=0.5 * inch)
    ci = f"{d_lo:+.3f} to {d_hi:+.3f}"
    s = [Paragraph(f"Syracuse defensive shot profile &mdash; scouting: {name}", st["h1"]),
         Paragraph(f"{C.SEASON_LABEL[season]} season, data through {C.DATA_CUTOFF} &middot; {games_used} usable games, {len(opp)} FGA with coordinates "
                   f"(games failing box-score reconciliation are excluded) &middot; opponent shots against non-Syracuse defenses only", st["sub"]),
         Spacer(1, 5)]
    head = Table([[f"{pt['baseline_pps']:.3f}", f"{pt['projected_pps']:.3f}", f"{d_pt:+.3f}"],
                  ["Their regional-efficiency PPS (shrunk)", "Projected PPS if their mix shifts like past Syracuse opponents", f"Change (95% interval {ci})"]],
                 colWidths=[2.15 * inch, 2.95 * inch, 2.2 * inch])
    head.setStyle(TableStyle([("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"), ("FONTSIZE", (0, 0), (-1, 0), 19),
                              ("FONTSIZE", (0, 1), (-1, 1), 7), ("TEXTCOLOR", (0, 1), (-1, 1), colors.HexColor(MUTED)),
                              ("TEXTCOLOR", (2, 0), (2, 0), colors.HexColor(ACCENT)), ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                              ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#f3f1ee")),
                              ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 4)]))
    sig = ("The interval excludes zero." if (d_lo > 0 or d_hi < 0) else
           "The interval includes zero: treat the projected change as directional, not established.")
    s += [head, Spacer(1, 3),
          Paragraph(f"<b>Reading this.</b> This number comes from regional efficiency (their points per shot in each court region) re-weighted by "
                    f"how opponents' shot mix shifts against Syracuse. It is <i>not</i> the expected-points model (page 2). {sig} "
                    f"In a walk-forward backtest ({pb['n_games']} Syracuse games) this projection forecast shot mix better than an untilted mix "
                    f"but did <i>not</i> forecast game PPS better than the opponent's own PPS to date (see page 2).", st["body"]),
          Spacer(1, 3), Image(str(chart), width=7.3 * inch, height=7.3 * inch * 3.1 / 7.6)]
    rows = [["Region", "Their FGA", "Their share", "League share", "Projected share vs SYR [95%]", "Their PPS*", "League PPS", "Tilt [95% CI]"]]
    for i, r in enumerate(R):
        rows.append([C.REGION_LABEL[r], f"{int(n_r[i])}", f"{pt['mix'][i]*100:.1f}%", f"{league_share[i]*100:.1f}%",
                     f"{pt['zmix'][i]*100:.1f}% [{z_lo[i]*100:.1f}, {z_hi[i]*100:.1f}]", f"{pt['pps_r'][i]:.2f}",
                     f"{league_pps_r[i]:.2f}", f"{tilt[i]:.2f}x [{tlo[i]:.2f}, {thi[i]:.2f}]"])
    t = Table(rows, colWidths=[1.45 * inch, 0.55 * inch, 0.7 * inch, 0.78 * inch, 1.5 * inch, 0.6 * inch, 0.65 * inch, 1.05 * inch])
    t.setStyle(TableStyle([("FONTSIZE", (0, 0), (-1, -1), 7.4), ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                           ("ALIGN", (1, 0), (-1, -1), "RIGHT"), ("LINEBELOW", (0, 0), (-1, 0), 0.6, colors.black),
                           ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f3f1ee")]),
                           ("TOPPADDING", (0, 0), (-1, -1), 2), ("BOTTOMPADDING", (0, 0), (-1, -1), 2)]))
    s += [Paragraph("Shot mix and efficiency by region", st["h2"]), t,
          Paragraph(f"*PPS is points per FGA, shrunk toward league average ({C.REGION_PPS_PRIOR} shots) and the mix toward league mix "
                    f"({C.REGION_MIX_PRIOR} shots). Tilt = share of Syracuse-faced FGA in a region / the same team-seasons' share against other defenses "
                    f"({int(eff['n_shots'])} FGA, {int(eff['n_games'])} games). Dashed arcs on the court mark the rim (4 ft) and short-2 (10 ft) boundaries.", st["small"]),
          Paragraph("Observations from the data (facts, not tactical conclusions)", st["h2"])]
    s += [Paragraph(o, st["bul"], bulletText="•") for o in obs]
    s += [PageBreak()]

    # ---- page 2 ----
    s += [Paragraph(f"{name}: shot quality, evidence and film review", st["h1"]),
          Paragraph("Model-based quantities on this page are separate from the page-1 projection.", st["sub"])]
    mrows = [["Region", "Their FGA", "Model xPts/shot (their shot locations & types)", "Actual pts/shot", "League model xPts/shot"]]
    for i, r in enumerate(R):
        mrows.append([C.REGION_LABEL[r], f"{int(n_r[i])}", f"{xr[r]:.2f}", f"{ar[r]:.2f}", f"{lr[r]:.2f}"])
    mrows.append(["All FGA", f"{len(opp)}", f"{opp.xfull.mean():.3f}", f"{opp.pts.mean():.3f}", f"{B.xfull.mean():.3f}"])
    mt = Table(mrows, colWidths=[1.7 * inch, 0.7 * inch, 2.4 * inch, 1.0 * inch, 1.4 * inch])
    mt.setStyle(TableStyle([("FONTSIZE", (0, 0), (-1, -1), 7.6), ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                            ("FONTNAME", (0, -1), (-1, -1), "Helvetica-Bold"), ("ALIGN", (1, 0), (-1, -1), "RIGHT"),
                            ("LINEBELOW", (0, 0), (-1, 0), 0.6, colors.black), ("LINEABOVE", (0, -1), (-1, -1), 0.4, colors.black),
                            ("ROWBACKGROUNDS", (0, 1), (-1, -2), [colors.white, colors.HexColor("#f3f1ee")]),
                            ("TOPPADDING", (0, 0), (-1, -1), 2), ("BOTTOMPADDING", (0, 0), (-1, -1), 2)]))
    s += [Paragraph("Model-based expected shot quality (their games to date)", st["h2"]), mt,
          Paragraph(f"Expected points come from a gradient-boosted shot model (location, type, period, shooter skill; out-of-fold, "
                    f"{res['model']['n_baseline_fga']:,} training FGA). Actual minus expected = {opp.pts.mean()-opp.xfull.mean():+.3f} pts/shot "
                    f"(game-bootstrap 95% interval {res_ci[0]:+.3f} to {res_ci[1]:+.3f}); with this few shots that is mostly noise. "
                    f"This is the shot quality they generate in general, <i>not</i> a prediction for the Syracuse game.", st["small"]),
          Paragraph("Backtest of the page-1 method", st["h2"]),
          Paragraph(f"Walk-forward over {pb['n_games']} Syracuse games using only earlier information. Game-level PPS error (MAE): tilt projection "
                    f"{bt['tilt_projection']['mae']:.3f}, opponent PPS to date {bt['naive_team_pps']['mae']:.3f}, league average "
                    f"{bt['league_pps']['mae']:.3f}; tilt minus naive {pb['mae_diff_tilt_minus_naive']:+.3f} "
                    f"(95% {pb['mae_diff_tilt_minus_naive_ci'][0]:+.3f} to {pb['mae_diff_tilt_minus_naive_ci'][1]:+.3f}) &rarr; no detectable gain on PPS. "
                    f"Shot-mix log score gain from the tilt: {pb['logscore_gain_per_shot']:+.3f} nats/shot "
                    f"(95% {pb['logscore_gain_per_shot_ci'][0]:+.3f} to {pb['logscore_gain_per_shot_ci'][1]:+.3f}) &rarr; the tilt does improve the mix forecast.", st["body"]),
          ]
    s += [Paragraph("Film-review questions", st["h2"])]
    s += [Paragraph(f, st["bul"], bulletText=f"{i+1}.") for i, f in enumerate(films)]
    if len(sim):
        srows = [["Prior opponent (team-season)", "Syracuse game", "Mix distance", "Their FGA", "PPS vs SYR (own norm)", "Corner share (norm)", "Short-2 share (norm)"]]
        for _, r in sim.iterrows():
            nm = r.team_season.split("_")[0]
            srows.append([team_name(nm) + " " + C.SEASON_LABEL[int(r.team_season.split("_")[1])], str(r.date), f"{r.l1:.2f}", f"{int(r.n)}",
                          f"{r.pps:.2f} ({r.base_pps:.2f})", f"{r.corner*100:.0f}% ({r.base_corner*100:.0f}%)", f"{r.short*100:.0f}% ({r.base_short*100:.0f}%)"])
        stb = Table(srows, colWidths=[1.85 * inch, 0.8 * inch, 0.7 * inch, 0.6 * inch, 1.2 * inch, 1.1 * inch, 1.1 * inch])
        stb.setStyle(TableStyle([("FONTSIZE", (0, 0), (-1, -1), 7), ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                                 ("ALIGN", (1, 0), (-1, -1), "RIGHT"), ("LINEBELOW", (0, 0), (-1, 0), 0.6, colors.black),
                                 ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f3f1ee")]),
                                 ("TOPPADDING", (0, 0), (-1, -1), 1.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 1.5)]))
        s += [Paragraph("Prior Syracuse games vs. opponents with the most similar normal shot mix (L1 distance)", st["h2"]), stb,
              Paragraph("Single games are noisy; use these as a film-pull list, not as evidence of what works.", st["small"])]
    s += [Spacer(1, 5), Paragraph(
        f"<b>Method and limits.</b> Shot-level ESPN play-by-play, {res['data_validation']['n_games']:,} games from {res['data_validation']['earliest_game_date']} "
        f"through {C.DATA_CUTOFF}. The data have no defensive-scheme labels: results describe shots against Syracuse, not zone possessions. "
        f"Tilt compares each opponent team-season with itself against other defenses (nested bootstrap over Syracuse and baseline games, joint draws). "
        f"Excludes turnovers, fouls, free throws and rebounds. Coordinates are calibrated to the arc and corner line "
        f"(scale {geo['scale']:.3f} units/ft). See docs/VALIDATION.md.", st["small"])]
    doc.build(s, onFirstPage=footer, onLaterPages=footer)
    chart.unlink()
    print(f"{name}: baseline {pt['baseline_pps']:.3f} -> projected {pt['projected_pps']:.3f} ({d_pt:+.3f}, 95% {ci}); wrote {out}")
    return dict(team=name, team_id=str(tid), games=games_used, fga=len(opp), baseline_pps=pt["baseline_pps"],
                projected_pps=pt["projected_pps"], delta=d_pt, delta_lo=float(d_lo), delta_hi=float(d_hi), pdf=str(out))


def main(ids):
    ctx = load_context()
    rng = np.random.default_rng(C.RANDOM_SEED)
    out = [build(t, ctx, rng) for t in ids]
    prev = results.load().get("reports", {})
    prev.update({o["team_id"]: o for o in out})
    results.update("reports", prev)


if __name__ == "__main__":
    main(sys.argv[1:] or ["201"])
