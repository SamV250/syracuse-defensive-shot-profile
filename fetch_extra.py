"""Pull full schedules for every team that has played Syracuse (mostly non-ACC schools), so each
opponent has its own non-Syracuse games for a paired, opponent-adjusted comparison.

Usage: python3 fetch_extra.py [season ...]   (default 2026 2027)
Writes data/shots_extra.parquet (only games not already in data/shots_acc.parquet).
"""
import sys

import pandas as pd

import model
from fetch_acc import team_games
from fetch_data import game_summary, shots_from


def main(seasons):
    acc = pd.read_parquet("data/shots_acc.parquet")
    have = set(acc.game_id)
    opp_ids = sorted(model.load().query("vs_syr").team_id.unique())
    # only teams short on non-Syracuse data
    oth = acc[acc.def_team_id != "183"].groupby("team_id").size()
    todo = [t for t in opp_ids if oth.get(t, 0) < 300]
    print(f"{len(todo)} opponent teams to expand", flush=True)
    games = {}
    for season in seasons:
        for t in todo:
            for gid, date, name in team_games(t, season):
                if gid not in have:
                    games.setdefault(gid, (date, name, season))
    print(f"{len(games)} new games", flush=True)
    rows = []
    for i, (gid, (date, name, season)) in enumerate(games.items(), 1):
        s = game_summary(gid)
        if not s:
            continue
        teams = [c["team"]["id"] for c in s["header"]["competitions"][0]["competitors"]]
        for r in shots_from(s, gid, date, name, season):
            others = [x for x in teams if x != r["team_id"]]
            r["def_team_id"] = others[0] if len(others) == 1 else None
            rows.append(r)
        if i % 100 == 0:
            print(f"  {i}/{len(games)}", flush=True)
    pd.DataFrame(rows).to_parquet("data/shots_extra.parquet", index=False)
    print(f"wrote {len(rows)} shots")


if __name__ == "__main__":
    main([int(a) for a in sys.argv[1:]] or [2026, 2027])
