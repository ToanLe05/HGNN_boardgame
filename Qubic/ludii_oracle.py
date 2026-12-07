"""Independent optional verification against official Ludii 1.3.14 ludii56.

Java/JPype are used only when this module is explicitly executed. They are
not required for native training. No authored replacement .lud is used.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import sys
from .rules import Board, move_name
from .topology import NODE_TO_LUDII, LUDII_TO_NODE, LUDII_LINES

PROJECT_ROOT = Path(__file__).resolve().parents[1]
GAME_PATH = '/lud/board/space/line/3D Tic-Tac-Toe.lud'

class LudiiOracle:
    def __init__(self, jar=None, work=None):
        import jpype
        from hgnn_boardgame.java_runtime import ensure_jvm
        jar=Path(jar or PROJECT_ROOT/'LudiiPythonAI/Ludii.jar').resolve()
        work=Path(work or PROJECT_ROOT/'outputs/cache/java'/'Qubic')
        ensure_jvm(jar,work)
        self.Context = jpype.JClass('other.context.Context')
        self.Trial = jpype.JClass('other.trial.Trial')
        options = jpype.JClass('java.util.ArrayList')()
        options.add('Board Size/4x4x4x4')  # official option spelling, not the default 3x3x3
        self.game = jpype.JClass('other.GameLoader').loadGameFromName(GAME_PATH, options)
        self.site_type = self.game.board().defaultSite()
        if int(self.game.board().numSites()) != 76:
            raise AssertionError('Expected 64 playable sites plus 12 neutral separators')
        self.jar_sha256 = hashlib.sha256(jar.read_bytes()).hexdigest()
        self.forced_passes = 0

    def start(self):
        context = self.Context(self.game, self.Trial(self.game))
        self.game.start(context)
        return context

    def moves(self, context):
        result = {}
        moves = self.game.moves(context).moves()
        for i in range(int(moves.size())):
            move = moves.get(i)
            destination = int(move.toNonDecision())
            if move.isPass() or destination not in LUDII_TO_NODE:
                raise AssertionError('Unexpected pass or nonplayable decision site')
            name = move_name(LUDII_TO_NODE[destination])
            if name in result:
                raise AssertionError('Duplicate placement')
            result[name] = move
        return result

    def assert_position(self, board, context):
        if board.variant != 'ludii56':
            raise ValueError('Official Ludii is ludii56; it cannot validate standard76')
        container = context.containerState(0)
        points = tuple(int(container.who(i, self.site_type)) for i in NODE_TO_LUDII)
        if board.outcome() is not None and board.outcome().winner is None:
            for _ in range(2):
                if context.trial().over():
                    break
                moves = self.game.moves(context).moves()
                if moves.size() != 1 or not moves.get(0).isPass():
                    raise AssertionError('Expected forced draw pass')
                self.game.apply(context, moves.get(0))
                self.forced_passes += 1
        terminal = bool(context.trial().over())
        if points != board.points or terminal != (board.outcome() is not None):
            raise AssertionError('Board/terminal mismatch')
        if not terminal:
            if int(context.state().mover()) != board.player or set(self.moves(context)) != set(board.legal_moves):
                raise AssertionError('Mover/legal moves mismatch')
        else:
            ranks = list(context.trial().ranking())
            winner = None if ranks[1] == ranks[2] else ranks[1] < ranks[2]
            if winner != board.outcome().winner:
                raise AssertionError('Winner mismatch')

    def compare(self, games=50, seed=1729):
        rng = random.Random(seed)
        checked = terminal = 0
        for _ in range(games):
            board, context = Board(variant='ludii56'), self.start()
            for _ in range(65):
                self.assert_position(board, context)
                checked += 1
                if board.outcome() is not None:
                    terminal += 1
                    break
                name = rng.choice(board.legal_moves)
                self.game.apply(context, self.moves(context)[name])
                board.push(name)
        return dict(games=games, terminal_games=terminal, positions_checked=checked,
                    seed=seed, variant='ludii56', jar_sha256=self.jar_sha256)

    def compare_lines(self):
        for line in LUDII_LINES:
            board, context = Board(variant='ludii56'), self.start()
            moves = []
            for k, node in enumerate(line):
                moves.append(move_name(node))
                if k < 3:
                    moves.append(next(move_name(i) for i in range(64)
                                      if i not in line and move_name(i) not in moves))
            for name in moves:
                self.assert_position(board, context)
                self.game.apply(context, self.moves(context)[name])
                board.push(name)
            self.assert_position(board, context)
            if board.outcome() is None or board.outcome().winner is not True:
                raise AssertionError('Winning line did not win')
        return dict(winning_lines_verified=len(LUDII_LINES))

    def compare_draw(self):
        from .fixtures import draw_moves
        board, context = Board(variant='ludii56'), self.start()
        for name in draw_moves():
            self.assert_position(board, context)
            self.game.apply(context, self.moves(context)[name])
            board.push(name)
        self.assert_position(board, context)
        return dict(plies=len(board.moves), result=board.outcome().result(), forced_passes=self.forced_passes)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--jar', type=Path)
    parser.add_argument('--games', type=int, default=50)
    parser.add_argument('--all-lines', action='store_true')
    parser.add_argument('--draw-fixture', action='store_true')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    oracle = LudiiOracle(args.jar)
    report = oracle.compare(args.games)
    if args.all_lines:
        report['lines'] = oracle.compare_lines()
    if args.draw_fixture:
        report['draw'] = oracle.compare_draw()
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report, indent=2))

if __name__ == '__main__':
    main()
