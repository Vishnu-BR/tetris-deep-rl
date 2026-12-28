"use strict";

(function defineRlEnv(global) {
  const { COLS, PIECES, ROWS, TetrisGame } = global.TetrisRL;

  class TetrisRLEnv {
    constructor() {
      this.game = new TetrisGame();
      this.previousScore = 0;
      this.previousLines = 0;
    }

    reset() {
      this.game.reset();
      this.previousScore = this.game.score;
      this.previousLines = this.game.lines;
      return this.getState();
    }

    step(action) {
      if (this.game.gameOver) {
        return {
          state: this.getState(),
          reward: 0,
          done: true,
          info: { reason: "game_over" },
        };
      }

      const legalActions = this.getLegalActions();
      const isLegal = legalActions.some(
        (candidate) => candidate.rotation === action.rotation && candidate.col === action.col
      );

      if (!isLegal) {
        this.game.gameOver = true;
        return {
          state: this.getState(),
          reward: -10,
          done: true,
          info: { reason: "illegal_action" },
        };
      }

      this.applyFinalPlacement(action);
      const reward = this.calculateReward();
      this.previousScore = this.game.score;
      this.previousLines = this.game.lines;

      return {
        state: this.getState(),
        reward,
        done: this.game.gameOver,
        info: {
          score: this.game.score,
          lines: this.game.lines,
          level: this.game.level,
        },
      };
    }

    getState() {
      return {
        board: this.game.board.map((row) => row.slice()),
        currentPiece: this.game.current.name,
        nextPiece: this.game.next.name,
        score: this.game.score,
        lines: this.game.lines,
        level: this.game.level,
        gameOver: this.game.gameOver,
      };
    }

    getLegalActions() {
      const actions = [];
      const piece = this.game.current;
      for (let rotation = 0; rotation < PIECES[piece.name].length; rotation += 1) {
        const cells = PIECES[piece.name][rotation];
        const width = Math.max(...cells.map(([, col]) => col)) + 1;
        for (let col = 0; col <= COLS - width; col += 1) {
          const candidate = { ...piece, rotation, row: 0, col };
          const landingRow = this.findLandingRow(candidate);
          if (landingRow !== null) actions.push({ rotation, col, landingRow });
        }
      }
      return actions;
    }

    isDone() {
      return this.game.gameOver;
    }

    candidateFeatures(action) {
      const board = this.simulateBoard(action);
      const heights = columnHeights(board);
      return {
        linesCleared: countFullLines(board),
        holes: countHoles(board, heights),
        aggregateHeight: heights.reduce((sum, value) => sum + value, 0),
        maxHeight: Math.max(...heights),
        bumpiness: heights.slice(1).reduce((sum, value, index) => sum + Math.abs(value - heights[index]), 0),
      };
    }

    applyFinalPlacement(action) {
      this.game.current.rotation = action.rotation;
      this.game.current.col = action.col;
      const landingRow = action.landingRow ?? this.findLandingRow(this.game.current);
      if (landingRow === null) {
        this.game.gameOver = true;
        return;
      }
      this.game.current.row = landingRow;
      this.game.lockPiece();
    }

    simulateBoard(action) {
      const piece = {
        ...this.game.current,
        rotation: action.rotation,
        col: action.col,
        row: 0,
      };
      const landingRow = action.landingRow ?? this.findLandingRow(piece);
      if (landingRow === null) return this.game.board.map((row) => row.slice());
      piece.row = landingRow;
      return this.game.cloneBoardWithPiece(piece);
    }

    findLandingRow(piece) {
      const candidate = { ...piece, row: 0 };
      if (this.game.collides(candidate, 0, 0, 0)) return null;
      while (!this.game.collides(candidate, 1, 0, 0)) {
        candidate.row += 1;
      }
      return candidate.row;
    }

    calculateReward() {
      const scoreGain = this.game.score - this.previousScore;
      const lineGain = this.game.lines - this.previousLines;
      const heights = columnHeights(this.game.board);
      const holes = countHoles(this.game.board, heights);
      const aggregateHeight = heights.reduce((sum, value) => sum + value, 0);
      const bumpiness = heights.slice(1).reduce((sum, value, index) => sum + Math.abs(value - heights[index]), 0);
      let reward =
        scoreGain / 100
        + lineGain * 2
        + 0.02
        - holes * 0.02
        - aggregateHeight * 0.002
        - bumpiness * 0.005;
      if (this.game.gameOver) reward -= 5;
      return reward;
    }
  }

  function countFullLines(board) {
    return board.filter((row) => row.every(Boolean)).length;
  }

  function columnHeights(board) {
    const heights = [];
    for (let col = 0; col < COLS; col += 1) {
      let height = 0;
      for (let row = 0; row < ROWS; row += 1) {
        if (board[row][col]) {
          height = ROWS - row;
          break;
        }
      }
      heights.push(height);
    }
    return heights;
  }

  function countHoles(board, heights) {
    let holes = 0;
    for (let col = 0; col < COLS; col += 1) {
      if (heights[col] === 0) continue;
      const firstFilledRow = ROWS - heights[col];
      for (let row = firstFilledRow + 1; row < ROWS; row += 1) {
        if (!board[row][col]) holes += 1;
      }
    }
    return holes;
  }

  global.TetrisRL = {
    ...(global.TetrisRL || {}),
    TetrisRLEnv,
  };
})(globalThis);
