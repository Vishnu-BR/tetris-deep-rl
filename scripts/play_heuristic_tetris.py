"""Run the heuristic Tetris baseline."""

from __future__ import annotations

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from tetris_rl.agents import choose_heuristic_placement
from tetris_rl.engine import DEFAULT_DIFFICULTY, TetrisGame
from tetris_rl.render import render_board


def main() -> None:
    game = TetrisGame(seed=7, difficulty=DEFAULT_DIFFICULTY)

    while not game.game_over and game.pieces_placed < 500:
        placement = choose_heuristic_placement(game.board, game.current_piece)
        if placement is None:
            break
        game.step(placement)

    print(render_board(game.board))
    print(f"pieces_placed={game.pieces_placed}")
    print(f"lines_cleared={game.total_lines_cleared}")
    print(f"score={game.score}")
    print(f"difficulty={game.difficulty_name()}")
    print(f"active_pieces={','.join(game.active_piece_names())}")
    print(f"game_over={game.game_over}")


if __name__ == "__main__":
    main()
