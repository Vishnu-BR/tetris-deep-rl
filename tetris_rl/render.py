"""Text rendering helpers for the simplified Tetris board."""

from __future__ import annotations

from tetris_rl.engine import Board


def render_board(board: Board) -> str:
    lines = []
    border = "+" + "-" * len(board[0]) + "+"
    lines.append(border)
    for row in board:
        cells = "".join("#" if cell else "." for cell in row)
        lines.append(f"|{cells}|")
    lines.append(border)
    return "\n".join(lines)

