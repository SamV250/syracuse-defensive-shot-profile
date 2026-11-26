"""Fetch ACC play-by-play shots (with coordinates) for a league baseline.

Usage: python3 fetch_acc.py [season_end_year ...]   (default: 2026 2027)
Reuses the raw-JSON cache in data/raw/ from fetch_data.py. Writes data/shots_acc.parquet,
one row per shot, with shooting team and defending team ids.
"""
import sys

import pandas as pd

from fetch_data import BASE, get, game_summary, shots_from  # noqa: F401

ACC = {
    "103": "Boston College", "25": "California", "228": "Clemson", "150": "Duke",
    "52": "Florida State", "59": "Georgia Tech", "97": "Louisville", "2390": "Miami",
    "152": "NC State", "153": "North Carolina", "87": "Notre Dame", "221": "Pittsburgh",
    "2567": "SMU", "24": "Stanford", "183": "Syracuse", "258": "Virginia",
    "259": "Virginia Tech", "154": "Wake Forest",
}


def team_games(team_id, season):
    d = get(f"{BASE}/teams/{team_id}/schedule", season=season)
    out = []
    for e in (d or {}).get("events", []):
        if e["competitions"][0]["status"]["type"]["completed"]:
            out.append((e["id"], e["date"], e["name"]))
    return out


def main(seasons):
    games = {}  # game_id -> (date, name, season), deduped across teams
    for season in seasons:
        for tid, tname in ACC.items():
            g = team_games(tid, season)
            print(f"{season} {tname}: {len(g)} games", flush=True)
            for gid, date, name in g:
                games.setdefault(gid, (date, name, season))
    print(f"{len(games)} unique games", flush=True)

    rows = []
    for i, (gid, (date, name, season)) in enumerate(games.items(), 1):
        s = game_summary(gid)
        if not s:
            continue
        teams = [c["team"]["id"] for c in s["header"]["competitions"][0]["competitors"]]
        for r in shots_from(s, gid, date, name, season):
            others = [t for t in teams if t != r["team_id"]]
            r["def_team_id"] = others[0] if len(others) == 1 else None
            rows.append(r)
        if i % 50 == 0:
            print(f"  {i}/{len(games)} games", flush=True)
    df = pd.DataFrame(rows)
    df.to_parquet("data/shots_acc.parquet", index=False)
    print(f"wrote {len(df)} shots")


if __name__ == "__main__":
    main([int(a) for a in sys.argv[1:]] or [2026, 2027])
