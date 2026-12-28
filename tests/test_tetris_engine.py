from __future__ import annotations

import unittest

from tetris_rl.agents import HeuristicWeights, choose_heuristic_placement, score_features
from tetris_rl.engine import DEFAULT_DIFFICULTY, Placement, TetrisGame, clear_lines, legal_placements_for_board
from tetris_rl.features import BoardFeatures, extract_features
from tetris_rl.pieces import ALL_PIECES, PHASE_ONE_PIECES


class TetrisEngineTests(unittest.TestCase):
    def test_game_starts_with_legal_placements(self) -> None:
        game = TetrisGame(piece_names=PHASE_ONE_PIECES, seed=1)

        self.assertGreater(len(game.legal_placements()), 0)

    def test_clear_lines_removes_full_rows(self) -> None:
        board = [
            [0, 0, 0, 0],
            [1, 1, 1, 1],
            [1, 0, 0, 1],
            [1, 1, 1, 1],
        ]

        cleared, lines = clear_lines(board)

        self.assertEqual(lines, 2)
        self.assertEqual(cleared[0], [0, 0, 0, 0])
        self.assertEqual(cleared[1], [0, 0, 0, 0])
        self.assertEqual(cleared[2:], [[0, 0, 0, 0], [1, 0, 0, 1]])

    def test_invalid_placement_causes_game_over(self) -> None:
        game = TetrisGame(piece_names=("O",), seed=1)

        result = game.step(Placement(rotation=99, col=99))

        self.assertTrue(result.game_over)
        self.assertTrue(game.game_over)

    def test_feature_extraction_counts_holes_and_heights(self) -> None:
        board = [
            [0, 0, 0, 0],
            [1, 1, 0, 0],
            [1, 0, 1, 0],
            [1, 1, 1, 0],
        ]

        features = extract_features(board)

        self.assertEqual(features.holes, 1)
        self.assertEqual(features.aggregate_height, 3 + 3 + 2 + 0)
        self.assertEqual(features.max_height, 3)

    def test_small_board_has_legal_o_piece_placements(self) -> None:
        board = [[0 for _ in range(4)] for _ in range(4)]

        placements = legal_placements_for_board(board, "O")

        self.assertEqual(placements, [Placement(rotation=0, col=0), Placement(rotation=0, col=1), Placement(rotation=0, col=2)])

    def test_heuristic_returns_legal_placement(self) -> None:
        game = TetrisGame(piece_names=PHASE_ONE_PIECES, seed=2)

        placement = choose_heuristic_placement(game.board, game.current_piece)

        self.assertIn(placement, game.legal_placements())

    def test_heuristic_penalizes_holes(self) -> None:
        weights = HeuristicWeights()
        clean = BoardFeatures(
            lines_cleared=0,
            holes=0,
            aggregate_height=8,
            max_height=3,
            bumpiness=2,
            wells=0,
        )
        holey = BoardFeatures(
            lines_cleared=0,
            holes=2,
            aggregate_height=8,
            max_height=3,
            bumpiness=2,
            wells=0,
        )

        self.assertGreater(score_features(clean, weights), score_features(holey, weights))

    def test_fixed_piece_game_keeps_configured_piece_pool(self) -> None:
        game = TetrisGame(piece_names=("O",), seed=3)

        self.assertEqual(game.active_piece_names(), ("O",))
        self.assertEqual(game.difficulty_name(), "fixed")

    def test_default_difficulty_unlocks_piece_pools_by_score(self) -> None:
        game = TetrisGame(seed=3, difficulty=DEFAULT_DIFFICULTY)

        self.assertEqual(game.active_piece_names(), ("I", "O", "T"))
        self.assertEqual(game.difficulty_name(), "easy")

        game.score = 5_000
        self.assertEqual(game.active_piece_names(), ("I", "O", "T", "J", "L"))
        self.assertEqual(game.difficulty_name(), "medium")

        game.score = 12_000
        self.assertEqual(game.active_piece_names(), ALL_PIECES)
        self.assertEqual(game.difficulty_name(), "hard")


if __name__ == "__main__":
    unittest.main()
