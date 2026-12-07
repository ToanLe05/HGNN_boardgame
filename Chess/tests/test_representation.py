"""State-dependent relations, history, special moves and discrete evolution."""
import unittest
import chess
import torch
from Chess.actions import encode_candidates, move_footprint
from Chess.encoding import board_to_tensor, repetition_counts, position_key
from Chess.environment import ChessEnvironment
from hgnn_boardgame.evolution import evolve_topology
from Chess.hypergraphs import create_chess_hyperedges, piece_movement_edges
from Chess.session import create_session
from Chess.config import TrainingConfig


class RepresentationTests(unittest.TestCase):
    def test_same_fen_different_history(self):
        board = chess.Board()
        for move in ['g1f3', 'g8f6', 'f3g1', 'f6g8'] * 2:
            board.push_uci(move)
        fresh = chess.Board(board.fen())
        before = list(board.move_stack)
        a, b = board_to_tensor(board), board_to_tensor(fresh)
        self.assertTrue(torch.equal(a[:, :22], b[:, :22]))
        self.assertFalse(torch.equal(a[:, 22:], b[:, 22:]))
        self.assertEqual(a[0, 23], 1)
        self.assertEqual(b[0, 23], 0)
        self.assertEqual(repetition_counts(board)[position_key(board)], 3)
        self.assertEqual(board.move_stack, before)
        env = ChessEnvironment(board)
        self.assertIsNone(env.outcome())
        with self.assertRaisesRegex(ValueError, 'disabled'): env.claim_draw()
        self.assertGreater(len(env.observe()['moves']), 0)
        env.step(chess.Move.from_uci('e2e4'))
        self.assertEqual(len(board.move_stack), 8)

    def test_prospective_repetition_and_automatic_draw(self):
        board = chess.Board()
        cycle = ['g1f3', 'g8f6', 'f3g1', 'f6g8']
        for uci in cycle + cycle[:3]: board.push_uci(uci)
        move = chess.Move.from_uci('f6g8')
        features = encode_candidates(board, [move])['features'][0]
        self.assertAlmostEqual(features[8].item(), .6)
        self.assertEqual(features[9], 1)
        self.assertEqual(board_to_tensor(board)[0, 23], 1)
        board.push(move)
        for uci in cycle * 2: board.push_uci(uci)
        env = ChessEnvironment(board)
        self.assertEqual(env.outcome().termination, chess.Termination.FIVEFOLD_REPETITION)
        self.assertEqual(env.observe()['moves'], [])

    def test_fifty_and_seventyfive(self):
        board = chess.Board('7k/8/8/8/8/8/R7/K7 w - - 99 1')
        self.assertEqual(board_to_tensor(board)[0, 24], 1)
        board.halfmove_clock = 150
        self.assertEqual(ChessEnvironment(board).outcome().termination,
                         chess.Termination.SEVENTYFIVE_MOVES)

    def test_special_move_footprints_and_promotions(self):
        board = chess.Board('r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1')
        self.assertTrue({chess.E1, chess.F1, chess.G1, chess.H1}.issubset(
            move_footprint(board, chess.Move.from_uci('e1g1'))))
        board = chess.Board('7k/8/8/3pP3/8/8/8/K7 w - d6 0 1')
        self.assertIn(chess.D5, move_footprint(board, chess.Move.from_uci('e5d6')))
        board = chess.Board('7k/P7/8/8/8/8/8/7K w - - 0 1')
        moves = [chess.Move.from_uci('a7a8' + piece) for piece in 'qrbn']
        features = encode_candidates(board, moves)['features']
        self.assertTrue(torch.equal(features[:, :4], torch.eye(4)))
        with self.assertRaises(ValueError): encode_candidates(board, [chess.Move.from_uci('a7b7')])

    def test_piece_edges_and_blockers(self):
        board = chess.Board()
        H = create_chess_hyperedges(board)
        self.assertEqual(H.shape, (64, 32))
        edges = piece_movement_edges(board)
        self.assertEqual(edges[chess.E2], {chess.E2, chess.E3, chess.E4})
        self.assertEqual(edges[chess.E7], {chess.E7, chess.E6, chess.E5})
        self.assertEqual(edges[chess.B1], {chess.B1, chess.A3, chess.C3})
        self.assertEqual(edges[chess.C1], {chess.C1})
        board = chess.Board('7k/8/8/8/8/P7/8/R6K w - - 0 1')
        edge = piece_movement_edges(board)[chess.A1]
        self.assertIn(chess.A2, edge)
        self.assertNotIn(chess.A3, edge)  # own blocker is not a destination
        self.assertNotIn(chess.A4, edge)

    def test_movement_edges_special_moves_pins_and_state_preservation(self):
        cases = [
            ('r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1', chess.E1, {chess.C1, chess.G1}),
            ('7k/8/8/3pP3/8/8/8/K7 w - d6 0 1', chess.E5, {chess.D6, chess.E6}),
            ('7k/P7/8/8/8/8/8/7K w - - 0 1', chess.A7, {chess.A8}),
        ]
        for fen, source, destinations in cases:
            board = chess.Board(fen)
            before = board.fen(), list(board.move_stack)
            self.assertTrue(destinations <= piece_movement_edges(board)[source])
            self.assertEqual(before, (board.fen(), board.move_stack))
        board = chess.Board('4r2k/8/8/8/8/8/4R3/4K3 w - - 0 1')
        edge = piece_movement_edges(board)[chess.E2]
        self.assertNotIn(chess.D2, edge)  # pinned rook cannot expose its king
        self.assertIn(chess.E8, edge)
        board = chess.Board('7k/8/8/3pP3/8/8/8/K7 w - d6 0 1')
        self.assertNotIn(chess.E4, piece_movement_edges(board)[chess.D5])

    def test_edges_match_legal_moves_for_every_piece_in_live_positions(self):
        import random
        rng = random.Random(71)
        board = chess.Board()
        for _ in range(60):
            if board.is_game_over():
                break
            edges = piece_movement_edges(board)
            self.assertEqual(set(edges), set(board.piece_map()))
            for square, piece in board.piece_map().items():
                if piece.color == board.turn:
                    expected = {square} | {m.to_square for m in board.legal_moves
                                           if m.from_square == square}
                    self.assertEqual(edges[square], expected)
            board.push(rng.choice(list(board.legal_moves)))
        board = chess.Board('r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 0 1')
        self.assertTrue({chess.C8, chess.G8} <= piece_movement_edges(board)[chess.E8])

    def test_evolution_selection_and_failure_atomicity(self):
        session = create_session(TrainingConfig(hidden_dim=8))
        before = session.agent.hgnn1.incidence.clone()
        weights = {k: v.clone() for k,v in session.agent.named_parameters()}
        history = evolve_topology(session, lambda agent: agent.hgnn1.incidence.sum().item(),
                                  generations=2, population_size=3, mutation_rate=1)
        self.assertGreaterEqual(history[1]['fitness'], history[0]['fitness'])
        self.assertGreater(session.agent.hgnn1.incidence.sum(), before.sum())
        for key, value in session.agent.named_parameters():
            self.assertTrue(torch.equal(value, weights[key]))
        before = session.agent.hgnn1.incidence.clone()
        with self.assertRaises(ValueError): evolve_topology(session, lambda agent: float('nan'))
        self.assertTrue(torch.equal(before, session.agent.hgnn1.incidence))


if __name__ == '__main__': unittest.main()
