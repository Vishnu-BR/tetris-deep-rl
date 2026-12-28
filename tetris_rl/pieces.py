"""Tetromino definitions and rotation helpers."""

from __future__ import annotations

from dataclasses import dataclass


Cell = tuple[int, int]


@dataclass(frozen=True)
class Piece:
    name: str
    rotations: tuple[tuple[Cell, ...], ...]


def _normalize(cells: tuple[Cell, ...]) -> tuple[Cell, ...]:
    min_row = min(row for row, _ in cells)
    min_col = min(col for _, col in cells)
    normalized = tuple(sorted((row - min_row, col - min_col) for row, col in cells))
    return normalized


def _rotations(base: tuple[Cell, ...]) -> tuple[tuple[Cell, ...], ...]:
    rotations: list[tuple[Cell, ...]] = []
    current = _normalize(base)

    for _ in range(4):
        if current not in rotations:
            rotations.append(current)

        max_row = max(row for row, _ in current)
        current = _normalize(tuple((col, max_row - row) for row, col in current))

    return tuple(rotations)


PIECES: dict[str, Piece] = {
    "I": Piece("I", _rotations(((0, 0), (0, 1), (0, 2), (0, 3)))),
    "O": Piece("O", _rotations(((0, 0), (0, 1), (1, 0), (1, 1)))),
    "T": Piece("T", _rotations(((0, 0), (0, 1), (0, 2), (1, 1)))),
    "S": Piece("S", _rotations(((0, 1), (0, 2), (1, 0), (1, 1)))),
    "Z": Piece("Z", _rotations(((0, 0), (0, 1), (1, 1), (1, 2)))),
    "J": Piece("J", _rotations(((0, 0), (1, 0), (1, 1), (1, 2)))),
    "L": Piece("L", _rotations(((0, 2), (1, 0), (1, 1), (1, 2)))),
}


PHASE_ONE_PIECES = ("I", "O", "T")
ALL_PIECES = tuple(PIECES.keys())

