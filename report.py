"""Two-page opponent scouting report: how an opponent's shot mix may change against Syracuse.

Page 1  plain-English bottom line, projection by shot category (three / layup-dunk-tip / two-point jumper),
        shot chart, how-sure-are-we table, data-derived observations
Page 2  Syracuse history context, model-based shot quality (separate quantity), backtest evidence,
        film-review questions, similar prior Syracuse opponents, what the analysis cannot establish

Everything is points per FIELD-GOAL ATTEMPT (not per possession). Requires the pipeline to have been run
(adjusted.py writes the category tilts + joint bootstrap draws).
Usage: python3 report.py <espn_team_id> [<espn_team_id> ...]       e.g. python3 report.py 201 150
"""
import json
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
import results
import scouting as SC

G = C.CATS
COLOR = {"three": "#D55E00", "close_type": "#0072B2", "jumper2": "#E69F00"}
SHORT = {"three": "3-pointers", "close_type": "Layup/dunk/tip", "jumper2": "2-pt jumpers"}
INK, MUTED, ACCENT = "#1f2a44", "#555555", "#C2410C"


def load_context():
    df, geo, gt, meta = F.load_analysis(write=False)
    sc = pd.read_parquet(C.PROCESSED / "scored_shots.parquet")
    df = df.merge(sc, on=["game_id", "play_id"], how="left")
    eff = pd.read_csv(C.OUT / "adjusted_effects.csv").iloc[0]
    draws = pd.read_csv(C.OUT / "adjusted_category_draws.csv")
    names = json.loads((C.PROCESSED / "teams.json").read_text())
    return df, geo, gt, eff, draws, results.load(), names


def draw_court(ax, geo):
    s, hx, hy, by = geo["scale"], geo["hoop_x"], geo["hoop_y"], geo["baseline_y"]
    ax.add_patch(Rectangle((hx - 25 * s, by), 50 * s, 47 * s, fill=False, lw=1.0, ec="#777777"))
    # lane (12 ft wide, free-throw line 19 ft from baseline) and free-throw circle: nominal NCAA dimensions at the fitted scale
    ax.add_patch(Rectangle((hx - 6 * s, by), 12 * s, 19 * s, fill=False, lw=0.8, ec="#999999"))
    ax.add_patch(Arc((hx, by + 19 * s), 12 * s, 12 * s, theta1=0, theta2=180, lw=0.8, ec="#999999"))
    ax.add_patch(Circle((hx, hy), 0.75 * s, fill=False, lw=1.2, ec="#C2410C"))
    ax.plot([hx - 3 * s, hx + 3 * s], [by + 4 * s, by + 4 * s], lw=1.2, color="#777777")  # backboard
    R3, cx, byk = geo["arc_radius"], geo["corner_xc"], geo["break_y"]
    th = np.degrees(np.arctan2(byk - hy, cx))
    ax.add_patch(Arc((hx, hy), 2 * R3, 2 * R3, theta1=th, theta2=180 - th, lw=1.0, ec="#444444"))
    for sx in (-1, 1):
        ax.plot([hx + sx * cx] * 2, [by, byk], lw=1.0, color="#444444")
    ax.set_xlim(hx - 25 * s - 1, hx + 25 * s + 1)
    ax.set_ylim(by - 2.5, by + 36 * s)
    ax.set_aspect("equal")
    ax.axis("off")


def make_chart(opp, geo, mix, zmix, zlo, zhi, path):
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.6, 2.55), gridspec_kw={"width_ratios": [1, 1.15]})
    draw_court(a, geo)
    for c in G:
        d = opp[opp.cat == c]
        a.scatter(d[d.made_i == 0].x, d[d.made_i == 0].y, s=9, facecolors="none", edgecolors=COLOR[c], linewidths=0.6, alpha=0.85)
        a.scatter(d[d.made_i == 1].x, d[d.made_i == 1].y, s=9, c=COLOR[c], linewidths=0, alpha=0.9, label=SHORT[c])
    a.set_title(f"Their {len(opp)} shots (filled = make, hollow = miss)", fontsize=8.5)
    a.legend(fontsize=6.5, frameon=False, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.1), handletextpad=0.2, columnspacing=0.8)
    idx = np.arange(len(G))
    b.bar(idx - 0.2, mix * 100, 0.4, color="#9aa5b1", label="Their normal mix")
    b.bar(idx + 0.2, zmix * 100, 0.4, color=ACCENT, label="Projected vs Syracuse (95% interval)",
          yerr=[(zmix - zlo) * 100, (zhi - zmix) * 100], error_kw=dict(lw=0.8, capsize=2))
    b.set_xticks(idx)
    b.set_xticklabels([SHORT[c] for c in G], fontsize=7.5)
    b.set_ylabel("% of their field-goal attempts", fontsize=8)
    b.set_ylim(0, max(60, float(np.max(np.maximum(zhi, mix)) * 100) + 24))
    b.tick_params(axis="y", labelsize=7)
    b.spines[["top", "right"]].set_visible(False)
    b.legend(fontsize=7, frameon=False, loc="upper left", ncol=1)
    b.set_title("Shot mix: normal vs projected", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(path, dpi=220)
    plt.close(fig)


def project_with_uncertainty(opp, tilt_pt, draws, league_share, league_pps, rng):
    """Joint draws: each iteration pairs one COMPLETE draw of the tilts with a resample of the opponent's games."""
    T = draws[[f"tilt_{c}" for c in G]].to_numpy()
    gc = [SC.group_counts(g) for _, g in opp.groupby("game_id")]
    pt = SC.project_counts(*SC.group_counts(opp), tilt_pt, league_share, league_pps)
    delta, zshare, dshare = np.empty(len(T)), np.empty((len(T), len(G))), np.empty((len(T), len(G)))
    for b in range(len(T)):
        i = rng.integers(0, len(gc), len(gc))
        pr = SC.project_counts(sum(gc[j][0] for j in i), sum(gc[j][1] for j in i), T[b], league_share, league_pps)
        delta[b] = pr["projected_pps"] - pr["baseline_pps"]
        zshare[b] = pr["zmix"]
        dshare[b] = pr["zmix"] - pr["mix"]
    return pt, delta, zshare, dshare


def similar_opponents(df, opp_mix, exclude_team, k=3):
    """Past Syracuse opponents whose normal (non-Syracuse) category mix is closest to this opponent's."""
    base = df[~df.vs_syr & df.team_season.isin(set(df[df.vs_syr].team_season))]
    base = base[base.team_id != exclude_team]
    mix = base.groupby(["team_season", "cat"]).size().unstack(fill_value=0).reindex(columns=G, fill_value=0)
    n = mix.sum(1)
    mix = mix[n >= C.MIN_BASELINE_SHOTS].div(n[n >= C.MIN_BASELINE_SHOTS], axis=0)
    dist = (mix - opp_mix).abs().sum(1).sort_values().head(k)
    rows = []
    for ts, dd in dist.items():
        b = df[(df.team_season == ts) & ~df.vs_syr]
        for gid, g in df[(df.team_season == ts) & df.vs_syr].groupby("game_id"):
            rows.append(dict(team_season=ts, l1=dd, date=g.date.iloc[0].date(), n=len(g), pps=g.pts.mean(), base_pps=b.pts.mean(),
                             three=g.is3.mean(), base_three=b.is3.mean(), jump=(g.cat == "jumper2").mean(), base_jump=(b.cat == "jumper2").mean()))
    return pd.DataFrame(rows)


def sgn(x, d=3):
    """Signed number without a negative zero (a value that rounds to 0 prints as 0.000)."""
    return f"{0:.{d}f}" if round(x, d) == 0 else f"{x:+.{d}f}"


def pctp(x, d=0):
    return f"{x * 100:.{d}f}%"


def build(tid, ctx, rng):
    df, geo, gt, eff, draws, res, names = ctx
    season = max(C.SEASONS)
    name = names.get(str(tid), C.ACC.get(str(tid), f"Team {tid}"))
    B = df[~df.vs_syr]
    opp = df[(df.team_id == str(tid)) & ~df.vs_syr & (df.season == season)]
    if opp.game_id.nunique() < 3 or len(opp) < C.BACKTEST_MIN_OPP_PRIOR_FGA:
        raise SystemExit(f"{name}: only {opp.game_id.nunique()} usable games / {len(opp)} FGA this season; not enough for a report.")
    league_share, league_pps, lg = SC.league_tables(B)
    tilt = np.array([eff[f"tilt_{c}"] for c in G])
    tlo = np.array([eff[f"tilt_{c}_lo"] for c in G])
    thi = np.array([eff[f"tilt_{c}_hi"] for c in G])
    pt, delta, zshare, dshare = project_with_uncertainty(opp, tilt, draws, league_share, league_pps, rng)
    d_lo, d_hi = np.percentile(delta, [2.5, 97.5])
    z_lo, z_hi = np.percentile(zshare, [2.5, 97.5], axis=0)
    d_pt = pt["projected_pps"] - pt["baseline_pps"]
    chart = C.OUT / f"_chart_{tid}.png"
    make_chart(opp, geo, pt["mix"], pt["zmix"], z_lo, z_hi, chart)
    n_c, pts_c = SC.group_counts(opp)
    games_used = opp.game_id.nunique()
    A, PL, BT = res["adjusted"], res["adjusted"]["placebo"], res["backtest"]["primary: same-season prior games"]
    m, pb = A["main"], BT["paired"]
    P = {c: i for i, c in enumerate(G)}

    # ---- observations (facts only) ----
    top = (opp.groupby("shooter_name").agg(fga=("pts", "size"), three=("is3", "mean")).sort_values("fga", ascending=False).head(3))
    made = opp[opp.made]
    lg_assist = B[B.made].assisted.mean()
    j = P["jumper2"]
    obs = [
        f"Shot mix: {pctp(pt['mix'][P['three']])} threes, {pctp(pt['mix'][P['close_type']])} layups/dunks/tips, {pctp(pt['mix'][j])} two-point jumpers "
        f"(league: {pctp(league_share[P['three']])} / {pctp(league_share[P['close_type']])} / {pctp(league_share[j])}).",
        f"Three-point attempts: {int(n_c[P['three']])} at {pts_c[P['three']] / max(n_c[P['three']], 1):.2f} points per attempt (league {league_pps[P['three']]:.2f}).",
        f"Two-point jump shots: {int(n_c[j])} at {pts_c[j] / max(n_c[j], 1):.2f} points per attempt (league {league_pps[j]:.2f}); "
        f"layups/dunks/tips: {int(n_c[P['close_type']])} at {pts_c[P['close_type']] / max(n_c[P['close_type']], 1):.2f} (league {league_pps[P['close_type']]:.2f}).",
        f"{pctp(made.assisted.mean())} of their made field goals are assisted (league {pctp(lg_assist)}).",
        "Highest-volume shooters: " + "; ".join(f"{n} ({int(r.fga)} FGA, {int(r.fga) / len(opp) * 100:.0f}% of team, {r.three * 100:.0f}% threes)" for n, r in top.iterrows()) + ".",
    ]
    sim = similar_opponents(df, pt["mix"], str(tid))
    films = [
        f"What actions create their {int(n_c[P['three']])} three-point attempts (transition, drive-and-kick, post kick-outs, set plays)? Tag the source on each clip.",
        f"Of their {int(n_c[j])} two-point jump shots, which are pull-ups, floaters, elbow or mid-post shots, and who takes them? The play-by-play cannot say.",
        f"{top.index[0]} takes {int(top.fga.iloc[0]) / len(opp) * 100:.0f}% of their attempts: how are those created, and does the mix change when {top.index[0].split()[0]} sits? (Lineup data is not in this dataset.)",
        "Opponents have made two-point jump shots worse than expected against Syracuse. On the prior games listed below, are those shots contested, late in the clock, or a particular type? Only film can tell.",
    ]

    # ---- PDF ----
    out = C.OUT / f"scouting_{name.split()[0].lower()}.pdf"
    st = dict(
        h1=ParagraphStyle("h1", fontName="Helvetica-Bold", fontSize=15, leading=18, textColor=colors.HexColor(INK)),
        sub=ParagraphStyle("sub", fontName="Helvetica", fontSize=8, leading=10, textColor=colors.HexColor(MUTED)),
        h2=ParagraphStyle("h2", fontName="Helvetica-Bold", fontSize=10, leading=12.5, spaceBefore=7, spaceAfter=2, textColor=colors.HexColor(INK)),
        body=ParagraphStyle("b", fontName="Helvetica", fontSize=8.8, leading=11.6),
        bul=ParagraphStyle("bu", fontName="Helvetica", fontSize=8.8, leading=11.6, leftIndent=12, bulletIndent=0, spaceAfter=1.5),
        box=ParagraphStyle("box", fontName="Helvetica", fontSize=9.2, leading=12.4, leftIndent=0),
        small=ParagraphStyle("s", fontName="Helvetica", fontSize=7, leading=8.8, textColor=colors.HexColor(MUTED)),
    )

    def footer(canvas, doc):
        canvas.saveState()
        canvas.setFont("Helvetica", 6.8)
        canvas.setFillColor(colors.HexColor(MUTED))
        canvas.drawString(0.6 * inch, 0.32 * inch, f"Independent analysis of public ESPN data through {C.DATA_CUTOFF}; points are per field-goal attempt, not per possession. Not affiliated with Syracuse University or ESPN.")
        canvas.drawRightString(7.9 * inch, 0.32 * inch, f"Page {doc.page}")
        canvas.restoreState()

    def tbl(rows, widths, fs=8, align_from=1, extra=()):
        t = Table(rows, colWidths=[w * inch for w in widths])
        t.setStyle(TableStyle([("FONTSIZE", (0, 0), (-1, -1), fs), ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                               ("ALIGN", (align_from, 0), (-1, -1), "RIGHT"), ("LINEBELOW", (0, 0), (-1, 0), 0.6, colors.black),
                               ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f3f1ee")]),
                               ("TOPPADDING", (0, 0), (-1, -1), 1.3), ("BOTTOMPADDING", (0, 0), (-1, -1), 1.3), *extra]))
        return t

    doc = SimpleDocTemplate(str(out), pagesize=letter, leftMargin=0.6 * inch, rightMargin=0.6 * inch, topMargin=0.5 * inch, bottomMargin=0.5 * inch)
    ci = f"{sgn(d_lo)} to {sgn(d_hi)}"
    three_p, jump_p = pt["zmix"][P["three"]], pt["zmix"][j]
    sig = "includes zero" if (d_lo <= 0 <= d_hi) else "excludes zero"
    first = name.split()[0]
    bottom = [
        f"<b>What {first} usually does.</b> {pctp(pt['mix'][P['three']])} of their shots are threes (league {pctp(league_share[P['three']])}); "
        f"{pctp(pt['mix'][j])} are two-point jump shots (league {pctp(league_share[j])}).",
        f"<b>What past Syracuse opponents have done.</b> Against Syracuse, teams have taken about {abs(1 - m['tilt_three']) * 100:.0f}% fewer threes than they usually do "
        f"({m['tilt_three']:.2f}x, 95% CI {m['tilt_three_lo']:.2f}-{m['tilt_three_hi']:.2f}; roughly {abs(pt['zmix'][P['three']] - pt['mix'][P['three']]) * 100:.0f} percentage points for this team) "
        f"and more two-point jump shots ({m['tilt_jumper2']:.2f}x). If {first} follows that pattern: about {pctp(three_p)} threes and {pctp(jump_p)} two-point jumpers.",
        f"<b>What it means for scoring.</b> The shift is worth {sgn(d_pt)} points per shot for {first} (95% interval {ci}, which {sig}): too small to separate from chance. "
        f"The stronger historical signal is on <i>two-point jump shots</i>, which opponents have made {abs(m['making_jumper2']) / 2 * 100:.0f} percentage points less often than expected against Syracuse "
        f"(lowest of {PL['n_defenses']} ACC defenses). What drives it cannot be established from play-by-play data: that is a film question.",
    ]
    s = [Paragraph(f"Syracuse defensive shot profile &mdash; scouting: {name}", st["h1"]),
         Paragraph(f"{C.SEASON_LABEL[season]} season, data through {C.DATA_CUTOFF} &middot; {games_used} usable games, {len(opp)} field-goal attempts "
                   f"(their games against other defenses only) &middot; Syracuse sample: {int(m['n_games'])} games, {int(m['n_shots'])} attempts", st["sub"]),
         Spacer(1, 4)]
    bx = Table([[Paragraph("<b>Bottom line (plain English)</b>", st["box"])]] + [[Paragraph(t, st["box"])] for t in bottom], colWidths=[7.3 * inch])
    bx.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#f3f1ee")), ("BOX", (0, 0), (-1, -1), 0.6, colors.HexColor(ACCENT)),
                            ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3), ("LEFTPADDING", (0, 0), (-1, -1), 7)]))
    head = Table([[f"{pt['baseline_pps']:.3f}", f"{pt['projected_pps']:.3f}", f"{sgn(d_pt)}"],
                  ["Their points per shot, normal (shrunk)", "Projected if their mix shifts like past Syracuse opponents", f"Change (95% interval {ci})"]],
                 colWidths=[2.15 * inch, 2.95 * inch, 2.2 * inch])
    head.setStyle(TableStyle([("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"), ("FONTSIZE", (0, 0), (-1, 0), 18), ("FONTSIZE", (0, 1), (-1, 1), 7),
                              ("TEXTCOLOR", (0, 1), (-1, 1), colors.HexColor(MUTED)), ("TEXTCOLOR", (2, 0), (2, 0), colors.HexColor(ACCENT)),
                              ("ALIGN", (0, 0), (-1, -1), "CENTER"), ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
                              ("LINEBELOW", (0, 1), (-1, 1), 0.4, colors.HexColor("#cccccc"))]))
    rows = [["Shot type", "Their\nshots", "Their\n%", "League\n%", "Projected %\n[95% interval]", "Change\n(pp)", "Change (x)\n[95% CI]", "Their\npts/shot*", "League\npts/shot"]]
    for i, c in enumerate(G):
        rows.append([C.CAT_LABEL[c], f"{int(n_c[i])}", pctp(pt["mix"][i], 1), pctp(league_share[i], 1),
                     f"{pt['zmix'][i] * 100:.1f}% [{z_lo[i] * 100:.1f}, {z_hi[i] * 100:.1f}]", f"{(pt['zmix'][i] - pt['mix'][i]) * 100:+.1f}",
                     f"{tilt[i]:.2f}x [{tlo[i]:.2f}, {thi[i]:.2f}]", f"{pt['pps_r'][i]:.2f}", f"{league_pps[i]:.2f}"])
    sure = [["How sure are we?", ""],
            ["SUPPORTED", f"Syracuse opponents take {m['tilt_three']:.2f}x their usual share of threes (CI {m['tilt_three_lo']:.2f}-{m['tilt_three_hi']:.2f}); same in both seasons, home and away. "
                          f"They make two-point jump shots {abs(m['making_jumper2']):.2f} pts/attempt worse than expected (CI {m['making_jumper2_lo']:+.2f} to {m['making_jumper2_hi']:+.2f})."],
            ["SUGGESTIVE", f"Total scoring per shot vs a team's own norm: {m['ppa']:+.3f} (CI {m['ppa_lo']:+.3f} to {m['ppa_hi']:+.3f}, includes zero). Other ACC defenses average {PL['other_ppa_median']:+.3f}, so this is not distinguishable from facing any ACC defense."],
            ["NOT ESTABLISHED", f"Why (zone vs man, personnel, pace). Any shot-location pattern: Syracuse's home-arena coordinates are unreliable, so locations rest on {res['location']['n_syr_games']} away games. "
                                f"A forecast better than the opponent's own history ({pb['n_games']}-game backtest: no detectable gain)."]]
    sure_t = Table([[a, Paragraph(b, ParagraphStyle("x", fontName="Helvetica", fontSize=7.8, leading=9.8))] for a, b in sure], colWidths=[1.1 * inch, 6.2 * inch])
    sure_t.setStyle(TableStyle([("FONTSIZE", (0, 0), (0, -1), 7.5), ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"), ("SPAN", (0, 0), (1, 0)),
                                ("TEXTCOLOR", (0, 1), (0, 1), colors.HexColor("#1b7a3a")), ("TEXTCOLOR", (0, 2), (0, 2), colors.HexColor("#9a6700")),
                                ("TEXTCOLOR", (0, 3), (0, 3), colors.HexColor("#a40000")), ("VALIGN", (0, 0), (-1, -1), "TOP"),
                                ("LINEBELOW", (0, 0), (-1, -1), 0.3, colors.HexColor("#dddddd")), ("TOPPADDING", (0, 0), (-1, -1), 2), ("BOTTOMPADDING", (0, 0), (-1, -1), 2)]))
    s += [bx, Spacer(1, 4), head, Spacer(1, 2), Image(str(chart), width=7.1 * inch, height=7.1 * inch * 2.55 / 7.6),
          tbl(rows, [1.32, 0.5, 0.5, 0.52, 1.3, 0.62, 1.2, 0.68, 0.66], fs=7.0),
          Paragraph(f"*Points per field-goal attempt (not per possession), shrunk toward league average ({C.REGION_PPS_PRIOR} shots); mix shrunk toward league mix ({C.REGION_MIX_PRIOR} shots). "
                    f"pp = percentage points; x = relative change in frequency (a team at 40% threes with 0.89x is at about 36%). The 95% interval comes from {len(draws):,} joint resamples of "
                    f"Syracuse's games and the opponent's games.", st["small"]), Spacer(1, 4), sure_t,
          Paragraph("Observations from the data (facts, not tactical conclusions)", st["h2"])]
    s += [Paragraph(o, st["bul"], bulletText="•") for o in obs]
    s += [PageBreak()]

    # ---- page 2 ----
    s += [Paragraph(f"{name}: Syracuse context, evidence and film review", st["h1"]),
          Paragraph("Quantities in separate sections below are different measurements: do not add them.", st["sub"])]
    hist = [["Syracuse history: 39 games vs same team-season elsewhere", "Estimate", "95% CI", "Reading"],
            ["Three-point share of attempts", f"{m['tilt_three']:.2f}x", f"{m['tilt_three_lo']:.2f} to {m['tilt_three_hi']:.2f}", "supported"],
            ["Two-point jump-shot share", f"{m['tilt_jumper2']:.2f}x", f"{m['tilt_jumper2_lo']:.2f} to {m['tilt_jumper2_hi']:.2f}", "small / uncertain"],
            ["Layup/dunk/tip share", f"{m['tilt_close_type']:.2f}x", f"{m['tilt_close_type_lo']:.2f} to {m['tilt_close_type_hi']:.2f}", "no change detected"],
            ["Points/shot expected from shot MIX alone", f"{sgn(m['selection'])}", f"{sgn(m['selection_lo'])} to {sgn(m['selection_hi'])}", "no change detected"],
            ["2-pt jump shots: actual minus expected (pts/attempt)", f"{m['making_jumper2']:+.3f}", f"{m['making_jumper2_lo']:+.3f} to {m['making_jumper2_hi']:+.3f}", f"supported (lowest of {PL['n_defenses']} ACC defenses)"],
            ["All shots: actual points per shot vs own norm", f"{m['ppa']:+.3f}", f"{m['ppa_lo']:+.3f} to {m['ppa_hi']:+.3f}", "not distinguishable from typical ACC defense"]]
    s += [tbl(hist, [3.15, 0.65, 1.1, 2.4], fs=7.4, align_from=1, extra=[("ALIGN", (3, 0), (3, -1), "LEFT"), ("LEFTPADDING", (3, 0), (3, -1), 10)]), Paragraph(
        "Association, not causation: differences between the same opponents' games against Syracuse and against others; the data contain no zone/man label. "
        "Mix-based expected points use each category's league average, so they do not depend on court coordinates.", st["small"])]
    xr = opp[opp.xfull.notna()]
    if len(xr):
        reg_rows = [["Region (their shots)", "Their shots", "Model\nxPts/shot", "Actual\npts/shot", "League model\nxPts/shot"]]
        lr = B[B.xfull.notna()].groupby("region").xfull.mean().reindex(C.REGIONS)
        xrr, arr = xr.groupby("region").xfull.mean().reindex(C.REGIONS), xr.groupby("region").pts.mean().reindex(C.REGIONS)
        nn = xr.groupby("region").size().reindex(C.REGIONS, fill_value=0)
        for r in C.REGIONS:
            reg_rows.append([C.REGION_LABEL[r], f"{int(nn[r])}", f"{xrr[r]:.2f}", f"{arr[r]:.2f}", f"{lr[r]:.2f}"])
        reg_rows.append(["All shots", f"{len(xr)}", f"{xr.xfull.mean():.3f}", f"{xr.pts.mean():.3f}", f"{B.xfull.mean():.3f}"])
        s += [Paragraph("Model-based expected shot quality (their own games; uses shot location and type)", st["h2"]),
              tbl(reg_rows, [2.2, 0.8, 1.5, 1.1, 1.7], fs=7.6, extra=[("FONTNAME", (0, -1), (-1, -1), "Helvetica-Bold"), ("LINEABOVE", (0, -1), (-1, -1), 0.4, colors.black)]),
              Paragraph(f"Gradient-boosted model (location, type, period, shooter skill; out-of-fold; {res['model']['n_baseline_fga']:,} training attempts). It does not see defenders, so it measures shot location and type, "
                        f"not difficulty. Actual minus expected = {sgn(xr.pts.mean() - xr.xfull.mean())} pts/shot for this opponent (mostly noise at this size); not a prediction for the Syracuse game.", st["small"])]
    s += [Paragraph("Backtest of the page-1 projection", st["h2"]),
          Paragraph(f"Walk-forward over {pb['n_games']} Syracuse games using only earlier information. Average miss in points per shot: projection {BT['tilt_projection']['mae']:.3f}, "
                    f"opponent's own record to date {BT['naive_team_pps']['mae']:.3f}, league average {BT['league_pps']['mae']:.3f}; projection minus own-record "
                    f"{pb['mae_diff_tilt_minus_naive']:+.3f} (95% {pb['mae_diff_tilt_minus_naive_ci'][0]:+.3f} to {pb['mae_diff_tilt_minus_naive_ci'][1]:+.3f}). "
                    f"Shot-mix forecast: {pb['logscore_gain_per_shot']:+.4f} log-score per shot vs no tilt "
                    f"(95% {pb['logscore_gain_per_shot_ci'][0]:+.4f} to {pb['logscore_gain_per_shot_ci'][1]:+.4f}). Neither is distinguishable from zero (small tilt, {pb['n_games']} games): "
                    f"use the projection to frame film review, not as a forecast.", st["body"]),
          Paragraph("Film-review questions", st["h2"])]
    s += [Paragraph(f, st["bul"], bulletText=f"{i + 1}.") for i, f in enumerate(films)]
    if len(sim):
        srows = [["Prior Syracuse opponent", "Game", "Mix\ngap", "Shots", "Pts/shot\n(own norm)", "3PA share\n(norm)", "2-pt jumper share\n(norm)"]]
        for _, r in sim.iterrows():
            nm = names.get(r.team_season.split("_")[0], r.team_season)
            srows.append([f"{nm} {C.SEASON_LABEL[int(r.team_season.split('_')[1])]}", str(r.date), f"{r.l1:.2f}", f"{int(r.n)}", f"{r.pps:.2f} ({r.base_pps:.2f})",
                          f"{r.three * 100:.0f}% ({r.base_three * 100:.0f}%)", f"{r.jump * 100:.0f}% ({r.base_jump * 100:.0f}%)"])
        s += [Paragraph("Prior Syracuse games vs. opponents with the most similar normal shot mix", st["h2"]),
              tbl(srows, [1.9, 0.8, 0.55, 0.5, 1.2, 1.1, 1.25], fs=7.4),
              Paragraph("Single games are noisy; use these as a film-pull list, not as evidence of what works.", st["small"])]
    s += [Paragraph("What this analysis cannot establish", st["h2"])]
    s += [Paragraph(t, st["bul"], bulletText="•") for t in [
        "Why opponents' shot mix differs against Syracuse (zone vs man, personnel, tempo): the data have no scheme labels; Syracuse possessions are not classified as zone.",
        "Anything about turnovers, free throws, rebounds, pace or possessions: all numbers are per field-goal attempt.",
        "Shot-location patterns against Syracuse (ESPN's home-arena coordinates are not comparable) or that a plan built on this projection would work (the backtest could not show it beats the opponent's own record)."]]
    s += [Spacer(1, 3), Paragraph(
        f"<b>Method.</b> ESPN play-by-play, {res['data_validation']['n_games']:,} games to {C.DATA_CUTOFF}; box-score-reconciled games only. See docs/VALIDATION.md and docs/RELEASE_AUDIT.md.", st["small"])]
    doc.build(s, onFirstPage=footer, onLaterPages=footer)
    chart.unlink()
    print(f"{name}: baseline {pt['baseline_pps']:.3f} -> projected {pt['projected_pps']:.3f} ({sgn(d_pt)}, 95% {ci}); wrote {out}")
    return dict(team=name, team_id=str(tid), games=games_used, fga=len(opp), baseline_pps=pt["baseline_pps"],
                projected_pps=pt["projected_pps"], delta=d_pt, delta_lo=float(d_lo), delta_hi=float(d_hi),
                three_share=float(pt["mix"][P["three"]]), projected_three_share=float(pt["zmix"][P["three"]]), pdf=str(out))


def main(ids):
    ctx = load_context()
    rng = np.random.default_rng(C.RANDOM_SEED)
    out = [build(t, ctx, rng) for t in ids]
    prev = results.load().get("reports", {})
    prev.update({o["team_id"]: o for o in out})
    results.update("reports", prev)


if __name__ == "__main__":
    main(sys.argv[1:] or ["201"])
