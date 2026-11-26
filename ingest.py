"""Download ESPN game summaries and build two tables.

  data/processed/shots.parquet  one row per shooting play (field goals AND free throws), see SCHEMA.md
  data/processed/games.parquet  one row per game, with box-score totals for reconciliation

Team universe = ACC teams + every team that played Syracuse in the configured seasons. All
completed games of those teams on or before config.DATA_CUTOFF are used (deduplicated by game id).
Raw responses are slimmed and cached in data/cache/, so re-runs are fast and offline-safe.

Usage: python3 ingest.py [--workers 4]
"""
import argparse
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import requests

import config as C

THREE_RE = re.compile(r"three point|3-pt|3pt", re.I)
ASSIST_RE = re.compile(r"Assisted by|\bassists\)", re.I)  # ESPN changed format mid-2025-26: "(X assists)"
SHOOTER_RE = re.compile(r"^(.*?)\s+(?:made|missed|makes|misses)\b")
SENTINEL = -1000  # ESPN uses values around -2.1e8 for "no coordinate"


def get(url, **params):
    for attempt in range(4):
        try:
            r = requests.get(url, params=params, timeout=30)
            r.raise_for_status()
            return r.json()
        except (requests.RequestException, ValueError):
            time.sleep(1.5 * (attempt + 1))
    return None


def cutoff_ts():
    return pd.Timestamp(C.DATA_CUTOFF, tz="UTC") + pd.Timedelta(days=1)


def team_games(team_id, season):
    """Completed games for a team-season dated before the cutoff: [(game_id, iso_date)]."""
    d = get(f"{C.ESPN_BASE}/teams/{team_id}/schedule", season=season)
    out = []
    for e in (d or {}).get("events", []):
        comp = e["competitions"][0]
        if comp["status"]["type"]["completed"] and pd.Timestamp(e["date"]) < cutoff_ts():
            out.append((e["id"], e["date"]))
    return out


def schedule_opponents(team_id, season):
    """Opponent ids for EVERY event on a team's schedule (completed or upcoming), so scouting targets
    that have not yet played Syracuse are in the data."""
    d = get(f"{C.ESPN_BASE}/teams/{team_id}/schedule", season=season)
    out = set()
    for e in (d or {}).get("events", []):
        out |= {c["team"]["id"] for c in e["competitions"][0]["competitors"] if c["team"]["id"] != team_id}
    return out


def slim(s):
    """Keep only what the parser needs, so the cache is ~20x smaller than the raw response."""
    comp = s["header"]["competitions"][0]
    return {
        "header": {"competitions": [{
            "date": comp.get("date"),
            "status": comp["status"],
            "competitors": [{"homeAway": c.get("homeAway"), "team": {"id": c["team"]["id"]}}
                            for c in comp["competitors"]],
        }]},
        "boxscore": {"teams": [{"team": {"id": t["team"]["id"]}, "statistics": t.get("statistics", [])}
                               for t in s.get("boxscore", {}).get("teams", [])]},
        "plays": s.get("plays", []),
    }


def game_summary(gid):
    f = C.CACHE / f"{gid}.json"
    if f.exists():
        return json.loads(f.read_text())
    s = get(f"{C.ESPN_BASE}/summary", event=gid)
    if not s or "plays" not in s:
        return None
    s = slim(s)
    f.write_text(json.dumps(s))
    time.sleep(0.15)
    return s


def _box(summary, team_id):
    for t in summary["boxscore"]["teams"]:
        if t["team"]["id"] == team_id:
            st = {x["name"]: x["displayValue"] for x in t["statistics"]}
            out = {}
            for key, name in (("fg", "fieldGoalsMade-fieldGoalsAttempted"),
                              ("tp", "threePointFieldGoalsMade-threePointFieldGoalsAttempted"),
                              ("ft", "freeThrowsMade-freeThrowsAttempted")):
                m, a = (st.get(name) or "nan-nan").split("-")
                out[f"box_{key}m"], out[f"box_{key}a"] = pd.to_numeric(m, errors="coerce"), pd.to_numeric(a, errors="coerce")
            return out
    return {}


def parse_game(gid, s):
    comp = s["header"]["competitions"][0]
    date = pd.Timestamp(comp["date"])
    if date.tzinfo is None:
        date = date.tz_localize("UTC")
    teams = {c["team"]["id"]: c.get("homeAway") for c in comp["competitors"]}
    ids = list(teams)
    season = date.year + (1 if date.month >= 8 else 0)  # season = ending year
    shots = []
    for p in s["plays"]:
        if not p.get("shootingPlay"):
            continue
        tid = (p.get("team") or {}).get("id")
        parts = p.get("participants") or []
        c = p.get("coordinate") or {}
        x, y = c.get("x"), c.get("y")
        has_xy = x is not None and y is not None and x > SENTINEL and y > SENTINEL
        text = p.get("text") or ""
        m = SHOOTER_RE.match(text)
        shots.append(dict(
            game_id=gid, play_id=str(p.get("id")), seq=str(p.get("sequenceNumber")),
            date=date, season=season, team_id=tid,
            def_team_id=next((t for t in ids if t != tid), None) if len(ids) == 2 else None,
            is_home=(teams.get(tid) == "home"),
            shooter_id=(parts[0].get("athlete") or {}).get("id") if parts else None,
            shooter_name=m.group(1) if m else None,
            period=p["period"]["number"], clock=p["clock"]["displayValue"],
            type=p["type"]["text"], text=text,
            made=bool(p.get("scoringPlay")),
            points_attempted_raw=p.get("pointsAttempted"),
            is3=bool(p.get("pointsAttempted") == 3 or THREE_RE.search(text)),
            assisted=bool(ASSIST_RE.search(text)),
            x=float(x) if has_xy else np.nan, y=float(y) if has_xy else np.nan,
            home_score=p.get("homeScore"), away_score=p.get("awayScore"),  # score AFTER the play
        ))
    game = dict(game_id=gid, date=date, season=season, n_plays=len(s["plays"]),
                home_id=next((t for t, h in teams.items() if h == "home"), None),
                away_id=next((t for t, h in teams.items() if h == "away"), None))
    for t in ids:
        for k, v in _box(s, t).items():
            game[f"{k}_{t}"] = v
    game["team_ids"] = ",".join(ids)
    return shots, game


def main(workers=4):
    C.CACHE.mkdir(parents=True, exist_ok=True)
    C.PROCESSED.mkdir(parents=True, exist_ok=True)
    syr = {gid for season in C.SEASONS for gid, _ in team_games(C.SYRACUSE_ID, season)}
    opp = set()
    for season in C.SEASONS:
        for gid, _ in team_games(C.SYRACUSE_ID, season):
            s = game_summary(gid)
            opp |= {c["team"]["id"] for c in s["header"]["competitions"][0]["competitors"]}
    for season in C.SEASONS:
        opp |= schedule_opponents(C.SYRACUSE_ID, season)
    universe = sorted(set(C.ACC) | opp)
    print(f"{len(syr)} Syracuse games; team universe = {len(universe)} teams", flush=True)

    def sched(args):
        return team_games(*args)
    jobs = [(t, season) for t in universe for season in C.SEASONS]
    with ThreadPoolExecutor(workers) as ex:
        sched_out = list(ex.map(sched, jobs))
    game_ids = sorted({gid for r in sched_out for gid, _ in r})
    print(f"{len(game_ids)} unique completed games on/before {C.DATA_CUTOFF}", flush=True)

    def fetch(gid):
        return gid, game_summary(gid)
    shots, games, failed = [], [], []
    with ThreadPoolExecutor(workers) as ex:
        for i, (gid, s) in enumerate(ex.map(fetch, game_ids), 1):
            if s is None:
                failed.append(gid)
                continue
            sh, g = parse_game(gid, s)
            shots += sh
            games.append(g)
            if i % 200 == 0:
                print(f"  {i}/{len(game_ids)}", flush=True)
    def name(tid):
        d = get(f"{C.ESPN_BASE}/teams/{tid}")
        return tid, (d["team"]["displayName"] if d else None)
    with ThreadPoolExecutor(workers) as ex:
        names = {t: n for t, n in ex.map(name, universe) if n}
    (C.PROCESSED / "teams.json").write_text(json.dumps(names, indent=1, sort_keys=True))
    df = pd.DataFrame(shots)
    gm = pd.DataFrame(games)
    df.to_parquet(C.PROCESSED / "shots.parquet", index=False)
    gm.to_parquet(C.PROCESSED / "games.parquet", index=False)
    print(f"wrote {len(df)} shooting plays, {len(gm)} games; failed downloads: {len(failed)} {failed[:5]}")
    if failed:
        (C.PROCESSED / "failed_games.txt").write_text("\n".join(failed))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    main(ap.parse_args().workers)
