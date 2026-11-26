"""Fetch Syracuse game play-by-play (shots + coordinates) from ESPN's public API.

Usage: python3 fetch_data.py [season_end_year ...]
Raw JSON is cached in data/raw/, shots are written to data/shots.parquet.
"""
import json
import sys
import time
from pathlib import Path

import pandas as pd
import requests

BASE = "https://site.api.espn.com/apis/site/v2/sports/basketball/mens-college-basketball"
TEAM_ID = "183"  # Syracuse
RAW = Path("data/raw")
RAW.mkdir(parents=True, exist_ok=True)


def get(url, **params):
    for attempt in range(3):
        try:
            r = requests.get(url, params=params, timeout=30)
            r.raise_for_status()
            return r.json()
        except requests.RequestException:
            time.sleep(1.5 * (attempt + 1))
    return None


def season_games(season):
    d = get(f"{BASE}/teams/{TEAM_ID}/schedule", season=season)
    out = []
    for e in (d or {}).get("events", []):
        comp = e["competitions"][0]
        if comp["status"]["type"]["completed"]:
            out.append((e["id"], e["date"], e["name"]))
    return out


def game_summary(gid):
    f = RAW / f"{gid}.json"
    if f.exists():
        return json.loads(f.read_text())
    s = get(f"{BASE}/summary", event=gid)
    if s:
        f.write_text(json.dumps(s))
        time.sleep(0.3)
    return s


def shots_from(summary, gid, date, name, season):
    rows = []
    for p in summary.get("plays", []):
        if not p.get("shootingPlay"):
            continue
        c = p.get("coordinate") or {}
        parts = p.get("participants") or []
        rows.append(
            dict(
                game_id=gid, date=date, game=name, season=season,
                team_id=(p.get("team") or {}).get("id"),
                shooter_id=(parts[0].get("athlete") or {}).get("id") if parts else None,
                period=p["period"]["number"],
                clock=p["clock"]["displayValue"],
                type=p["type"]["text"],
                text=p.get("text"),
                made=bool(p.get("scoringPlay")),
                pts_att=p.get("pointsAttempted"),
                x=c.get("x"), y=c.get("y"),
                home_score=p.get("homeScore"), away_score=p.get("awayScore"),
            )
        )
    return rows


def main(seasons):
    rows = []
    for season in seasons:
        games = season_games(season)
        print(f"season {season}: {len(games)} completed games", flush=True)
        for gid, date, name in games:
            s = game_summary(gid)
            if s:
                rows += shots_from(s, gid, date, name, season)
    df = pd.DataFrame(rows)
    df.to_parquet("data/shots.parquet", index=False)
    print(f"wrote {len(df)} shots")


if __name__ == "__main__":
    main([int(a) for a in sys.argv[1:]] or [2023, 2024, 2025, 2026, 2027])
