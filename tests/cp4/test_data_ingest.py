from datetime import date
import io
import json

from cp4.data import dates, identity, pgn_stream, timecontrol
from cp4.data.dedup import canonical_game_id, reduce_games
from cp4.data.ingest import convert, game_fingerprint


PGN = '''[Event "Test classical"]
[Site "https://lichess.org/broadcast/example/round-1/ABCDEFGH/abcdefgh"]
[Date "2026.08.10"]
[Round "1.1"]
[White "Gukesh D"]
[Black "Example, Henry"]
[WhiteElo "2700"]
[BlackElo "2500"]
[WhiteFideId "46616543"]
[TimeControl "40/7200:1800+30"]
[Result "1-0"]

1. e4 {[%clk 1:59:50] [%eval 0.4] Best move was d4} e5 {[%clk 1:59:30]}
(1... c5 {[%eval 0.1]}) 2. Nf3 {[%clk 1:59:25]} 1-0
'''
SOURCE = {'path': 'fixture.pgn', 'month': '2026-08'}


def test_stream_strips_evals_variations_and_text_and_preserves_clocks():
    games = list(pgn_stream.game_texts(io.StringIO(PGN + '\n' + PGN)))
    assert len(games) == 2
    row = convert(games[0], SOURCE, 1)
    assert row['moves_uci'] == ['e2e4', 'e7e5', 'g1f3']
    assert row['clocks_s'] == [7190, 7170, 7165] and row['clocks_valid']
    assert row['game_id'] == game_fingerprint(['e2e4', 'e7e5', 'g1f3'])
    assert row['white_target'] == 'gukesh' and row['white_identity'] == 'fide_id'
    assert row['round_id'] == 'ABCDEFGH' and row['lichess_game_id'] == 'abcdefgh'
    assert row['venue'] == 'unknown' and row['format'] == 'classical'
    assert all(token not in json.dumps(row, default=str) for token in ('[%eval', 'Best move', 'c7c5'))


def test_format_precedence_and_known_control():
    headers = {'Event': 'Classical 2026', 'TimeControl': '40/7200:1800+30'}
    day = date(2026, 8, 10)
    assert timecontrol.classify(headers, [900, 900], 'match', 1, day, 'round-1-armageddon')[0] == 'armageddon'
    assert timecontrol.classify(headers, [7190, 7190], 'match', 1, day, 'rapid-tiebreak')[3] == 'format_conflict'
    wcc = timecontrol.classify({'TimeControl': '40/7200:20/3600:900+30'}, [7100, 7100], timecontrol.WCC_SLUG, 7, day)
    assert wcc[0] == 'classical' and wcc[2] == [(40, 7200, 0), (None, 1800, 30)]
    assert timecontrol.clocks_valid([7000, 6900, 6980, 6880], wcc[2])
    assert not timecontrol.clocks_valid([7000, 6900, 7010, 6880], wcc[2])


def test_strict_name_requires_matching_event_and_elo_trajectory():
    raw = convert(PGN, SOURCE, 1)
    raw['date_best'] = date(2026, 8, 10)
    named = {**raw, 'white_key': 'name:gukesh d', 'white_fide': None, 'white_identity': 'name_loose'}
    wrong_event = {**named, 'event_key': 'unrelated'}
    wrong_rating = {**named, 'white_elo': 2200}
    identity.corroborate_targets([raw, named, wrong_event, wrong_rating])
    assert named['white_identity'] == 'name_strict' and named['white_key'] == 'fide:46616543'
    assert wrong_event['white_identity'] == wrong_rating['white_identity'] == 'name_loose'
    assert identity.side_identity({'White': 'Gukesh D', 'WhiteFideId': '99999999'}, 'White')[4] is None


def test_prefix_dedup_preserves_most_complete_board():
    sample = convert(PGN, SOURCE, 1)
    short = {**sample, 'game_id': 'short', 'result': '*', 'n_plies': 12,
             'moves_uci': ['m'] * 12, 'clocks_s': [100] * 12}
    long = {**short, 'game_id': 'long', 'result': '1-0', 'n_plies': 13,
            'moves_uci': ['m'] * 12 + ['other'], 'clocks_s': [100] * 13, 'source_index': 2}
    winners, changes, aliases = reduce_games([short, long])
    assert winners == [long] and canonical_game_id('short', aliases) == 'long'
    assert changes[0]['action'] == 'prefix'


def test_event_month_assignment_and_verified_date_override():
    first = convert(PGN, SOURCE, 1)
    second = {**first, 'round_id': 'BCDEFGHI', 'dump_month': '2026-09'}
    dates.assign([first, second], {}, {'BCDEFGHI': date(2026, 9, 2)}, {})
    assert first['event_month'] == second['event_month'] == '2026-08'
    assert first['date_uncertain'] and first['in_dsc_window']
    assert second['date_source'] == 'lichess_round_schedule' and not second['date_uncertain'] and not second['in_dsc_window']
