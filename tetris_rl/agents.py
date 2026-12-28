"""Baseline placement selectors for simplified Tetris."""

from __future__ import annotations

from dataclasses import dataclass
import random

from tetris_rl.engine import Board, Placement, legal_placements_for_board
from tetris_rl.features import BoardFeatures, candidate_features


@dataclass(frozen=True)
class HeuristicWeights:
    lines_cleared: float = 1.00
    holes: float = -0.80
    aggregate_height: float = -0.08
    max_height: float = -0.10
    bumpiness: float = -0.18
    wells: float = -0.04


def choose_random_placement(
    board: Board,
    piece_name: str,
    rng: random.Random,
) -> Placement | None:
    placements = legal_placements_for_board(board, piece_name)
    if not placements:
        return None
    return rng.choice(placements)


def choose_heuristic_placement(
    board: Board,
    piece_name: str,
    weights: HeuristicWeights = HeuristicWeights(),
) -> Placement | None:
    placements = legal_placements_for_board(board, piece_name)
    if not placements:
        return None

    return max(
        placements,
        key=lambda placement: score_features(candidate_features(board, piece_name, placement), weights),
    )


def score_features(features: BoardFeatures, weights: HeuristicWeights = HeuristicWeights()) -> float:
    return (
        weights.lines_cleared * features.lines_cleared
        + weights.holes * features.holes
        + weights.aggregate_height * features.aggregate_height
        + weights.max_height * features.max_height
        + weights.bumpiness * features.bumpiness
        + weights.wells * features.wells
    )
