from datetime import date

import pytest

from scripts.v4_studio_evidence import paired_legacy, player_profiles, policy_metrics, position_phase


def test_stockfish_ranks_include_moves_outside_the_cached_top_five():
    rows = [{"rank": rank, "confidence": None, "nll": None} for rank in (1, 4, None)]
    assert policy_metrics(rows) == {"n": 3, "top1": 1 / 3, "top3": 1 / 3, "top5": 2 / 3,
                                    "ll": None, "ece": None}


def test_legacy_matched_positions_require_player_move_and_prefix():
    ref = [{"pos_id": "canonical:1", "game_id": "canonical", "ply": 1, "played": "e7e5", "target": "sindarov"}]
    row = {"game_id": "alias", "ply": 1, "status": "ok", "forced": False, "player": "sindarov",
           "played_uci": "e7e5", "distribution_complete": True, "rank_played": 1, "p_top1": .7, "logp_played": -.4}
    recent = {"alias": ["e2e4", "e7e5"]}
    assert paired_legacy(ref, [row], recent, {"canonical": ["e2e4"]}, {"alias": "canonical"}) == [
        {"rank": 1, "confidence": .7, "nll": .4}]
    for bad_row, history in ((row, ["d2d4"]), ({**row, "player": "gukesh"}, ["e2e4"]),
                             ({**row, "played_uci": "c7c5"}, ["e2e4"])):
        with pytest.raises(ValueError, match="match the legacy forecast"):
            paired_legacy(ref, [bad_row], recent, {"canonical": history}, {"alias": "canonical"})


def test_classical_profiles_use_recorded_moves_and_pre_move_clocks():
    game = {"format": "classical", "tc_schedule": [{"moves": None, "seconds": 5400, "increment": 30}],
            "date_best": date(2024, 1, 1), "white_target": "gukesh", "black_target": "sindarov",
            "result": "1/2-1/2", "moves_uci": ["e2e4", "d7d5", "e4d5"], "clocks_s": [255, 200, 300],
            "round_url": "https://lichess.org/broadcast/", "event": "Historical game"}
    profiles = player_profiles([game, {**game, "format": "blitz"}], [game])
    assert profiles["gukesh"]["games"] == 1
    assert profiles["gukesh"]["results"]["white"]["draws"] == 1
    assert profiles["gukesh"]["opening"]["white"] == [{"move": "e4", "games": 1}]
    assert profiles["sindarov"]["opening"]["black"] == [{"against": "e4", "move": "d5", "games": 1}]
    assert profiles["gukesh"]["phases"]["opening"]["captures"] == 1
    assert profiles["gukesh"]["clock"] == {"recorded": 2, "under_five_minutes": 1}
    assert profiles["sindarov"]["clock"]["under_five_minutes"] == 0
    assert profiles["sindarov"]["head_to_head"][0]["white"] == "gukesh"


def test_phase_assignment_is_exclusive_even_for_early_low_material():
    assert position_phase(19, True) == "opening"
    assert position_phase(70, False) == "middlegame"
    assert position_phase(20, True) == "endgame"
