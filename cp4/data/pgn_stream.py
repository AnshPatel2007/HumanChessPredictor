"""Stream official PGNs, preserving only mainstream moves and clocks."""

import io
import re

import chess.pgn
import zstandard


TAG = re.compile(r'^\[(\w+)\s+"((?:[^"\\]|\\.)*)"\]\s*$')


def game_texts(stream):
    lines = []
    previous_blank = True
    for line in stream:
        if previous_blank and line.startswith('[Event "'):
            if lines:
                yield "".join(lines)
            lines = []
        if lines or line.strip():
            lines.append(line)
        previous_blank = not line.strip()
    if lines:
        yield "".join(lines)


def archive_games(path):
    with path.open("rb") as source, zstandard.ZstdDecompressor().stream_reader(source) as reader:
        with io.TextIOWrapper(reader, encoding="utf-8-sig", newline=None) as text:
            yield from game_texts(text)


def headers(text):
    tags = {}
    for line in io.StringIO(text):
        if not line.startswith("["):
            break
        match = TAG.fullmatch(line)
        if match:
            tags[match[1]] = re.sub(r'\\(["\\])', r'\1', match[2])
    return tags


class MainlineBuilder(chess.pgn.GameBuilder):
    def begin_variation(self):
        return chess.pgn.SKIP

    def end_variation(self):
        # The parser closes skipped variations without a corresponding stack entry.
        pass

    def handle_error(self, error):
        self.game.errors.append(error)


def mainline(text):
    game = chess.pgn.read_game(io.StringIO(text), Visitor=MainlineBuilder)
    if game is None or game.errors or game.board().fen() != chess.STARTING_FEN:
        raise ValueError("invalid PGN mainline")
    nodes = list(game.mainline())
    if not nodes:
        raise ValueError("no mainline moves")
    return [node.move.uci() for node in nodes], [node.clock() for node in nodes], game.headers["Result"]
