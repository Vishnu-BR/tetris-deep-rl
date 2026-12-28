"""Core simplified Tetris engine using final-placement actions."""

from __future__ import annotations

from dataclasses import dataclass
import random

from tetris_rl.pieces import ALL_PIECES, PIECES


Board = list[list[int]]


@dataclass(frozen=True)
class Placement:
    rotation: int
    col: int


@dataclass(frozen=True)
class DifficultyLevel:
    min_score: int
    piece_names: tuple[str, ...]
    name: str


@dataclass(frozen=True)
class DifficultyConfig:
    levels: tuple[DifficultyLevel, ...]

    def piece_names_for_score(self, score: int) -> tuple[str, ...]:
        available = self.levels[0]
        for level in self.levels:
            if score >= level.min_score:
                available = level
            else:
                break
        return available.piece_names

    def level_name_for_score(self, score: int) -> str:
        level_name = self.levels[0].name
        for level in self.levels:
            if score >= level.min_score:
                level_name = level.name
            else:
                break
        return level_name


DEFAULT_DIFFICULTY = DifficultyConfig(
    levels=(
        DifficultyLevel(min_score=0, piece_names=("I", "O", "T"), name="easy"),
        DifficultyLevel(min_score=5_000, piece_names=("I", "O", "T", "J", "L"), name="medium"),
        DifficultyLevel(min_score=12_000, piece_names=ALL_PIECES, name="hard"),
    )
)


@dataclass(frozen=True)
class StepResult:
    lines_cleared: int
    game_over: bool
    placed_cells: tuple[tuple[int, int], ...]


class TetrisGame:
    def __init__(
        self,
        width: int = 10,
        height: int = 20,
        piece_names: tuple[str, ...] = ALL_PIECES,
        seed: int | None = None,
        difficulty: DifficultyConfig | None = None,
    ) -> None:
        if width <= 0 or height <= 0:
            raise ValueError("Board dimensions must be positive.")
        if not piece_names:
            raise ValueError("At least one piece type is required.")
        configured_pieces = set(piece_names)
        if difficulty is not None:
            for level in difficulty.levels:
                configured_pieces.update(level.piece_names)
        unknown = configured_pieces - set(PIECES)
        if unknown:
            raise ValueError(f"Unknown piece names: {sorted(unknown)}")
        if difficulty is not None and not difficulty.levels:
            raise ValueError("Difficulty config must include at least one level.")

        self.width = width
        self.height = height
        self.piece_names = piece_names
        self.difficulty = difficulty
        self.rng = random.Random(seed)
        self.board: Board = self.empty_board()
        self.game_over = False
        self.score = 0
        self.pieces_placed = 0
        self.total_lines_cleared = 0
        self.current_piece = self._next_piece()
        self.next_piece = self._next_piece()

    def empty_board(self) -> Board:
        return [[0 for _ in range(self.width)] for _ in range(self.height)]

    def clone_board(self) -> Board:
        return [row[:] for row in self.board]

    def legal_placements(self) -> list[Placement]:
        return legal_placements_for_board(self.board, self.current_piece)

    def step(self, placement: Placement) -> StepResult:
        if self.game_over:
            raise RuntimeError("Cannot step after game over.")

        legal = self.legal_placements()
        if placement not in legal:
            self.game_over = True
            return StepResult(lines_cleared=0, game_over=True, placed_cells=())

        board_after, placed_cells = place_on_board(self.board, self.current_piece, placement)
        self.board, lines = clear_lines(board_after)
        self.score += score_lines(lines)
        self.total_lines_cleared += lines
        self.pieces_placed += 1
        self.current_piece = self.next_piece
        self.next_piece = self._next_piece()

        if not self.legal_placements():
            self.game_over = True

        return StepResult(lines_cleared=lines, game_over=self.game_over, placed_cells=placed_cells)

    def _next_piece(self) -> str:
        return self.rng.choice(self.active_piece_names())

    def active_piece_names(self) -> tuple[str, ...]:
        if self.difficulty is None:
            return self.piece_names
        return self.difficulty.piece_names_for_score(self.score)

    def difficulty_name(self) -> str:
        if self.difficulty is None:
            return "fixed"
        return self.difficulty.level_name_for_score(self.score)


def legal_placements_for_board(board: Board, piece_name: str) -> list[Placement]:
    width = len(board[0])
    placements: list[Placement] = []
    piece = PIECES[piece_name]

    for rotation_index, cells in enumerate(piece.rotations):
        piece_width = max(col for _, col in cells) + 1
        for col in range(width - piece_width + 1):
            row = landing_row(board, cells, col)
            if row is not None:
                placements.append(Placement(rotation=rotation_index, col=col))

    return placements


def landing_row(board: Board, cells: tuple[tuple[int, int], ...], col_offset: int) -> int | None:
    height = len(board)
    last_valid_row: int | None = None

    for row_offset in range(-4, height):
        if collides(board, cells, row_offset, col_offset):
            break
        last_valid_row = row_offset

    if last_valid_row is None:
        return None

    placed_rows = [last_valid_row + row for row, _ in cells]
    if any(row < 0 for row in placed_rows):
        return None

    return last_valid_row


def collides(
    board: Board,
    cells: tuple[tuple[int, int], ...],
    row_offset: int,
    col_offset: int,
) -> bool:
    height = len(board)
    width = len(board[0])

    for row, col in cells:
        board_row = row_offset + row
        board_col = col_offset + col
        if board_col < 0 or board_col >= width or board_row >= height:
            return True
        if board_row >= 0 and board[board_row][board_col]:
            return True

    return False


def place_on_board(
    board: Board,
    piece_name: str,
    placement: Placement,
) -> tuple[Board, tuple[tuple[int, int], ...]]:
    piece = PIECES[piece_name]
    cells = piece.rotations[placement.rotation]
    row_offset = landing_row(board, cells, placement.col)

    if row_offset is None:
        raise ValueError("Cannot place piece in invalid placement.")

    new_board = [row[:] for row in board]
    placed_cells: list[tuple[int, int]] = []
    for row, col in cells:
        board_row = row_offset + row
        board_col = placement.col + col
        new_board[board_row][board_col] = 1
        placed_cells.append((board_row, board_col))

    return new_board, tuple(placed_cells)


def clear_lines(board: Board) -> tuple[Board, int]:
    width = len(board[0])
    remaining = [row for row in board if not all(row)]
    lines_cleared = len(board) - len(remaining)
    new_rows = [[0 for _ in range(width)] for _ in range(lines_cleared)]
    return new_rows + remaining, lines_cleared


def score_lines(lines: int) -> int:
    return {0: 0, 1: 100, 2: 300, 3: 500, 4: 800}.get(lines, lines * 200)
