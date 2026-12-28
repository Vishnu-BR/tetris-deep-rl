"""Board feature extraction for Tetris RL candidate placements."""

from __future__ import annotations

from dataclasses import dataclass

from tetris_rl.engine import Board, Placement, place_on_board, clear_lines


@dataclass(frozen=True)
class BoardFeatures:
    lines_cleared: int
    holes: int
    aggregate_height: int
    max_height: int
    bumpiness: int
    wells: int

    def as_tuple(self) -> tuple[float, ...]:
        return (
            float(self.lines_cleared),
            float(self.holes),
            float(self.aggregate_height),
            float(self.max_height),
            float(self.bumpiness),
            float(self.wells),
        )


def candidate_features(board: Board, piece_name: str, placement: Placement) -> BoardFeatures:
    placed_board, _ = place_on_board(board, piece_name, placement)
    cleared_board, lines = clear_lines(placed_board)
    return extract_features(cleared_board, lines_cleared=lines)


def extract_features(board: Board, lines_cleared: int = 0) -> BoardFeatures:
    heights = column_heights(board)
    return BoardFeatures(
        lines_cleared=lines_cleared,
        holes=count_holes(board, heights),
        aggregate_height=sum(heights),
        max_height=max(heights) if heights else 0,
        bumpiness=sum(abs(a - b) for a, b in zip(heights, heights[1:])),
        wells=count_wells(heights),
    )


def column_heights(board: Board) -> list[int]:
    height = len(board)
    width = len(board[0])
    heights: list[int] = []

    for col in range(width):
        col_height = 0
        for row in range(height):
            if board[row][col]:
                col_height = height - row
                break
        heights.append(col_height)

    return heights


def count_holes(board: Board, heights: list[int]) -> int:
    height = len(board)
    holes = 0

    for col, col_height in enumerate(heights):
        first_filled_row = height - col_height
        if col_height == 0:
            continue
        for row in range(first_filled_row + 1, height):
            if not board[row][col]:
                holes += 1

    return holes


def count_wells(heights: list[int]) -> int:
    wells = 0
    width = len(heights)

    for col, current in enumerate(heights):
        left = heights[col - 1] if col > 0 else current + 1
        right = heights[col + 1] if col < width - 1 else current + 1
        if current < left and current < right:
            wells += min(left, right) - current

    return wells

