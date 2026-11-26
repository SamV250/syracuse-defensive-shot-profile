import numpy as np
import pandas as pd
import pytest

import config as C
import ingest
import validate_data as V


def play(i, text, typ="JumpShot", made=False, team="183", pa=2, xy=(25, 10), shooting=True):
    d = {"id": str(i), "sequenceNumber": str(i), "type": {"text": typ}, "text": text, "scoringPlay": made,
         "team": {"id": team}, "participants": [{"athlete": {"id": "9"}}], "period": {"number": 1},
         "clock": {"displayValue": "10:00"}, "shootingPlay": shooting, "pointsAttempted": pa}
    if xy is not None:
        d["coordinate"] = {"x": xy[0], "y": xy[1]}
    return d


def summary(plays):
    return {"header": {"competitions": [{"date": "2026-01-10T00:00Z", "status": {"type": {"completed": True}},
                                         "competitors": [{"homeAway": "home", "team": {"id": "183"}},
                                                         {"homeAway": "away", "team": {"id": "5"}}]}]},
            "boxscore": {"teams": [
                {"team": {"id": "183"}, "statistics": [
                    {"name": "fieldGoalsMade-fieldGoalsAttempted", "displayValue": "1-4"},
                    {"name": "threePointFieldGoalsMade-threePointFieldGoalsAttempted", "displayValue": "1-2"},
                    {"name": "freeThrowsMade-freeThrowsAttempted", "displayValue": "0-0"}]},
                {"team": {"id": "5"}, "statistics": []}]},
            "plays": plays}


def test_parse_flags_three_when_points_attempted_is_zero():
    s = summary([play(1, "A B makes 24-foot three point jumper", made=True, pa=0)])
    shots, _ = ingest.parse_game("g1", s)
    assert shots[0]["is3"] is True


def test_parse_two_when_points_attempted_two_and_no_three_text():
    shots, _ = ingest.parse_game("g1", summary([play(1, "A B misses layup", "LayUpShot", pa=2)]))
    assert shots[0]["is3"] is False


def test_sentinel_coordinates_become_nan():
    shots, _ = ingest.parse_game("g1", summary([play(1, "A B misses jumper", xy=(-214748340, -214748340))]))
    assert np.isnan(shots[0]["x"]) and np.isnan(shots[0]["y"])


def test_missing_coordinate_block_becomes_nan():
    shots, _ = ingest.parse_game("g1", summary([play(1, "A B misses jumper", xy=None)]))
    assert np.isnan(shots[0]["x"])


@pytest.mark.parametrize("text", ["Jo Do made Layup. Assisted by Al Bo.", "Jo Do makes layup (Al Bo assists)"])
def test_assist_detected_in_both_espn_text_formats(text):
    shots, _ = ingest.parse_game("g1", summary([play(1, text, "LayUpShot", made=True)]))
    assert shots[0]["assisted"] is True


def test_shooter_name_parsed_in_both_formats():
    for t in ["Jo Do made Layup.", "Jo Do makes layup", "Jo Do misses jumper", "Jo Do missed Jumper."]:
        shots, _ = ingest.parse_game("g1", summary([play(1, t)]))
        assert shots[0]["shooter_name"] == "Jo Do"


def test_non_shooting_plays_ignored_and_box_parsed():
    s = summary([play(1, "turnover", shooting=False), play(2, "A B makes layup", "LayUpShot", made=True)])
    shots, game = ingest.parse_game("g1", s)
    assert len(shots) == 1 and game["box_fga_183"] == 4 and game["box_tpa_183"] == 2


def _clean_tables():
    s = summary([play(i, f"A B misses jumper {i}", made=False) for i in range(4)])
    shots, game = ingest.parse_game("g1", s)
    shots = pd.DataFrame(shots)
    shots["made"] = shots.made.astype(bool)
    # assisted share guard needs made FGs in a plausible range: add alternating assisted makes
    made = pd.DataFrame([dict(shots.iloc[0], play_id=f"m{i}", seq=f"m{i}", made=True, assisted=(i % 2 == 0)) for i in range(10)])
    return pd.concat([shots, made], ignore_index=True), pd.DataFrame([game])


def test_assert_valid_accepts_clean_data():
    V.assert_valid(*_clean_tables())


def test_assert_valid_rejects_duplicate_play_ids():
    shots, games = _clean_tables()
    with pytest.raises(AssertionError, match="duplicate"):
        V.assert_valid(pd.concat([shots, shots.iloc[[0]]], ignore_index=True), games)


def test_assert_valid_rejects_games_after_cutoff():
    shots, games = _clean_tables()
    games = games.assign(date=pd.Timestamp("2027-01-01", tz="UTC"))
    with pytest.raises(AssertionError, match="CUTOFF"):
        V.assert_valid(shots, games)


def test_assert_valid_rejects_missing_columns():
    shots, games = _clean_tables()
    with pytest.raises(AssertionError, match="missing columns"):
        V.assert_valid(shots.drop(columns=["x"]), games)


def test_assert_valid_rejects_assist_parser_regression():
    shots, games = _clean_tables()
    shots["assisted"] = False
    with pytest.raises(AssertionError, match="assisted share"):
        V.assert_valid(shots, games)


def test_box_reconciliation_flags_mismatch():
    shots, games = _clean_tables()
    tg = V.team_game_counts(shots, games)
    row = tg[tg.team_id == "183"].iloc[0]
    assert row.pl_fga == 14 and row.box_fga == 4 and row.d_fga == 10
    gt = V.game_table(shots, games, tg)
    assert not gt.box_ok.iloc[0] and not gt.usable.iloc[0]


def test_cutoff_is_inclusive_of_cutoff_day():
    assert ingest.cutoff_ts() == pd.Timestamp(C.DATA_CUTOFF, tz="UTC") + pd.Timedelta(days=1)
