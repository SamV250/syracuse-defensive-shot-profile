"""One-page opponent report: how a team's offense is projected to fare against Syracuse's zone.

Method (shot mix only; the shot-making effect against Syracuse was not detectable, see README):
  1. Opponent's current-season shots -> share and shrunk points/shot (PPS) by region.
  2. "Zone tilt" per region = share of FGA vs Syracuse / the SAME teams' share vs other defenses
     (opponent-adjusted, from adjusted.py; run it first).
  3. Projected mix = opponent mix x tilt (renormalised); projected PPS = sum(mix x opponent PPS).
  4. 95% interval from bootstrapping the opponent's games AND Syracuse's games.

Usage: python3 report.py [espn_team_id] [season_end_year]     (default: Oklahoma 201, 2027)
"""
import sys
from pathlib import Path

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
from reportlab.platypus import Image, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

import model
from fetch_acc import team_games
from fetch_data import BASE, game_summary, get, shots_from

REGIONS = ["rim", "paint", "midrange", "corner3", "above_break3"]
LABEL = {"rim": "Rim", "paint": "Paint (non-rim 2s)", "midrange": "Midrange",
         "corner3": "Corner 3", "above_break3": "Above-break 3"}
K = 30  # shrinkage strength (shots) toward league PPS by region
NBOOT = 3000
rng = np.random.default_rng(1)


def opponent_shots(team_id, season):
    name = get(f"{BASE}/teams/{team_id}")["team"]["displayName"]
    rows = []
    games = team_games(team_id, season)
    for gid, date, gname in games:
        s = game_summary(gid)
        if not s:
            continue
        teams = [c["team"]["id"] for c in s["header"]["competitions"][0]["competitors"]]
        for r in shots_from(s, gid, date, gname, season):
            others = [t for t in teams if t != r["team_id"]]
            r["def_team_id"] = others[0] if len(others) == 1 else None
            rows.append(r)
    df = model.featurize(pd.DataFrame(rows))
    return name, df[df.team_id == str(team_id)].copy(), len(games)


def region_stats(df):
    n = df.groupby("region").size().reindex(REGIONS, fill_value=0)
    pts = df.assign(p=df.made * df.pts_att).groupby("region").p.sum().reindex(REGIONS, fill_value=0)
    return n.to_numpy(float), pts.to_numpy(float)


def project(n_o, pts_o, tilt, lg_pps):
    mix = n_o / n_o.sum()
    pps = (pts_o + K * lg_pps) / (n_o + K)
    zmix = mix * tilt
    zmix /= zmix.sum()
    return mix, zmix, pps, float((mix * pps).sum()), float((zmix * pps).sum())


def bootstrap(opp, tilt0, se_log, lg_pps):
    og = opp.game_id.unique()
    o_by = {g: region_stats(d) for g, d in opp.groupby("game_id")}
    out = []
    for _ in range(NBOOT):
        o = [o_by[g] for g in rng.choice(og, len(og))]
        n_o, p_o = sum(x[0] for x in o), sum(x[1] for x in o)
        tilt = tilt0 * np.exp(rng.normal(0, se_log))
        _, _, _, a, b = project(n_o, p_o, tilt, lg_pps)
        out.append(b - a)
    return np.percentile(out, [2.5, 97.5])


def draw_court(ax):
    hx, hy = model.HOOP
    ax.add_patch(Rectangle((0, 0), 50, 47, fill=False, lw=1, ec="#888"))
    ax.add_patch(Rectangle((hx - 6, 0), 12, 19, fill=False, lw=1, ec="#888"))
    ax.add_patch(Circle((hx, hy), 0.75, fill=False, lw=1.2, ec="#d44500"))
    r = 23.25
    ax.add_patch(Arc((hx, hy), 2 * r, 2 * r, theta1=15, theta2=165, lw=1, ec="#888"))
    ax.plot([hx - r * np.cos(np.radians(15)), hx - r * np.cos(np.radians(15))], [0, hy + r * np.sin(np.radians(15))], c="#888", lw=1)
    ax.plot([hx + r * np.cos(np.radians(15)), hx + r * np.cos(np.radians(15))], [0, hy + r * np.sin(np.radians(15))], c="#888", lw=1)
    ax.set_xlim(0, 50)
    ax.set_ylim(0, 40)
    ax.set_aspect("equal")
    ax.axis("off")


def make_chart(opp, mix, zmix, path):
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.4, 3.0), gridspec_kw={"width_ratios": [1, 1.25]})
    draw_court(a)
    m, x = opp[opp.made == 1], opp[opp.made == 0]
    a.scatter(x.x, x.y, s=7, c="#bbbbbb", lw=0, label="Miss")
    a.scatter(m.x, m.y, s=9, c="#d44500", lw=0, label="Make")
    a.set_title("Their shots (all)", fontsize=9)
    a.legend(fontsize=7, frameon=False, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.12))
    idx = np.arange(len(REGIONS))
    b.bar(idx - 0.2, mix * 100, 0.4, color="#9aa5b1", label="Normal")
    b.bar(idx + 0.2, zmix * 100, 0.4, color="#d44500", label="Projected vs zone")
    b.set_xticks(idx)
    b.set_xticklabels(["Rim", "Paint", "Mid", "Corner 3", "Above-brk 3"], fontsize=7)
    b.set_ylabel("% of FGA", fontsize=8)
    b.tick_params(axis="y", labelsize=7)
    b.spines[["top", "right"]].set_visible(False)
    b.legend(fontsize=7, frameon=False)
    b.set_title("Shot mix: normal vs. projected against the zone", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main(team_id="201", season=2027):
    Path("outputs").mkdir(exist_ok=True)
    league = model.load()
    syr = league[league.vs_syr]
    others = league[~league.vs_syr]
    base_shares = (others.groupby("region").size().reindex(REGIONS) / len(others)).to_numpy()
    syr_shares = (syr.groupby("region").size().reindex(REGIONS) / len(syr)).to_numpy()
    adj = pd.read_csv("outputs/adjusted_tilt.csv", index_col="region").loc[REGIONS]  # adjusted.py
    tilt = adj.adj_tilt.to_numpy()  # opponent-adjusted (paired within team)
    se_log = (np.log(adj.tilt_hi) - np.log(adj.tilt_lo)).to_numpy() / 3.92
    lg_pps = (others.assign(p=others.made * others.pts_att).groupby("region").p.mean()
              .reindex(REGIONS)).to_numpy()

    name, opp, ngames = opponent_shots(team_id, season)
    if len(opp) < 100:
        sys.exit(f"{name}: only {len(opp)} usable shots with coordinates; too few for a report.")
    n_o, p_o = region_stats(opp)
    mix, zmix, pps, normal, zone = project(n_o, p_o, tilt, lg_pps)
    lo, hi = bootstrap(opp, tilt, se_log, lg_pps)
    delta = zone - normal
    chart = "outputs/_chart.png"
    make_chart(opp, mix, zmix, chart)

    # ---- auto takeaways (only statements the data supports) ----
    tk = []
    ci = f"95% CI {lo:+.3f} to {hi:+.3f}"
    sig = "the interval excludes zero" if (lo > 0 or hi < 0) else "the interval includes zero, so treat as a lean, not a finding"
    tk.append(f"Projected mix cost vs. the zone: <b>{delta:+.3f} pts/shot</b> ({ci}); {sig}.")
    c3 = mix[REGIONS.index("corner3")]
    tk.append(f"Corner 3s are {c3*100:.1f}% of their FGA (league {base_shares[3]*100:.1f}%); "
              f"the zone allows few ({syr_shares[3]*100:.1f}% of opponent FGA).")
    pi = REGIONS.index("paint")
    tk.append(f"Paint (non-rim 2s): {mix[pi]*100:.1f}% of their FGA ({int(n_o[pi])} shots) at PPS {pps[pi]:.2f} "
              f"vs. league {lg_pps[pi]:.2f}; the zone concedes more of these shots "
              f"({syr_shares[pi]*100:.1f}% of opponent FGA vs. {base_shares[pi]*100:.1f}%).")
    a3 = REGIONS.index("above_break3")
    tk.append(f"Above-break 3s: {mix[a3]*100:.1f}% of FGA at PPS {pps[a3]:.2f} (league {lg_pps[a3]:.2f}).")

    # ---- PDF ----
    out = Path(f"outputs/zone_report_{name.split()[0].lower()}.pdf")
    h1 = ParagraphStyle("h1", fontName="Helvetica-Bold", fontSize=16, leading=19, textColor=colors.HexColor("#d44500"))
    h2 = ParagraphStyle("h2", fontName="Helvetica-Bold", fontSize=10, leading=13, spaceBefore=6)
    body = ParagraphStyle("b", fontName="Helvetica", fontSize=8.6, leading=11.5)
    small = ParagraphStyle("s", fontName="Helvetica", fontSize=6.8, leading=8.6, textColor=colors.HexColor("#555555"))
    doc = SimpleDocTemplate(str(out), pagesize=letter, leftMargin=0.6 * inch, rightMargin=0.6 * inch,
                            topMargin=0.5 * inch, bottomMargin=0.45 * inch)
    s = [Paragraph(f"Zone scouting report: Syracuse vs. {name}", h1),
         Paragraph(f"{season - 1}-{str(season)[2:]} season &middot; {ngames} completed games, {len(opp)} FGA with coordinates", small),
         Spacer(1, 6)]
    head = Table([[f"{normal:.3f}", f"{zone:.3f}", f"{delta:+.3f}"],
                  ["Their normal PPS", "Projected PPS vs zone", f"Change ({ci.replace('95% CI ', '')})"]],
                 colWidths=[2.3 * inch] * 3)
    head.setStyle(TableStyle([("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"), ("FONTSIZE", (0, 0), (-1, 0), 20),
                              ("FONTSIZE", (0, 1), (-1, 1), 7.5), ("TEXTCOLOR", (0, 1), (-1, 1), colors.HexColor("#555555")),
                              ("ALIGN", (0, 0), (-1, -1), "CENTER"), ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#f4f1ee")),
                              ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 4)]))
    s += [head, Spacer(1, 4), Image(chart, width=7.0 * inch, height=7.0 * inch * 3.0 / 7.4)]
    rows = [["Region", "Their FGA", "Normal share", "Projected share", "Their PPS*", "League PPS", "Zone tilt"]]
    for i, r in enumerate(REGIONS):
        rows.append([LABEL[r], f"{int(n_o[i])}", f"{mix[i]*100:.1f}%", f"{zmix[i]*100:.1f}%",
                     f"{pps[i]:.2f}", f"{lg_pps[i]:.2f}", f"{tilt[i]:.2f}x"])
    t = Table(rows, colWidths=[1.5 * inch, 0.8 * inch, 0.95 * inch, 1.05 * inch, 0.85 * inch, 0.9 * inch, 0.75 * inch])
    t.setStyle(TableStyle([("FONTSIZE", (0, 0), (-1, -1), 8), ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                           ("ALIGN", (1, 0), (-1, -1), "RIGHT"), ("LINEBELOW", (0, 0), (-1, 0), 0.6, colors.black),
                           ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f4f1ee")]),
                           ("TOPPADDING", (0, 0), (-1, -1), 2), ("BOTTOMPADDING", (0, 0), (-1, -1), 2)]))
    s += [Paragraph("Shot mix by region", h2), t, Paragraph("What to watch", h2)]
    s += [Paragraph("&bull; " + x, body) for x in tk]
    s += [Spacer(1, 6), Paragraph(
        f"<b>Method.</b> Shot-quality model trained on {len(others)/1000:.0f}k FGA against non-Syracuse defenses (ESPN play-by-play, "
        f"18 ACC teams plus everyone who played Syracuse, 2025-26 and 2026-27); calibrated on held-out games. Against Syracuse "
        f"({len(syr)} FGA, {syr.game_id.nunique()} games) opponents' <i>shot selection</i> is measurably worse but "
        f"shot-making is not detectably different, so this projection changes only the shot mix. *PPS is shrunk toward "
        f"league average by region (k={K} shots). Interval bootstraps the opponent's games and the zone tilt. Tilt is opponent-adjusted "
        f"(paired within team); this opponent's own strength is captured by its own shot mix. Excludes turnovers, fouls, free throws and offensive rebounds. Small samples early in the season.", small)]
    doc.build(s)
    print(f"{name}: normal {normal:.3f} -> zone {zone:.3f} ({delta:+.3f}, {ci}); wrote {out}")


if __name__ == "__main__":
    a = sys.argv[1:]
    main(*(a[0:1] or ["201"]), *(int(x) for x in a[1:2]))
