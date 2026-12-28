"use strict";

(function defineAiDemo(global) {
  const { COLS, PIECES, ROWS } = global.TetrisRL;

  class HeuristicAI {
    constructor(game) {
      this.game = game;
      this.plan = [];
      this.lastPiece = null;
    }

    update() {
      if (this.game.gameOver || this.game.paused) return;
      if (this.lastPiece !== this.game.current) {
        this.lastPiece = this.game.current;
        this.plan = this.createPlan();
      }

      const action = this.plan.shift();
      if (action === "left") this.game.move(-1);
      else if (action === "right") this.game.move(1);
      else if (action === "rotate") this.game.rotate();
      else if (action === "drop") this.game.hardDrop();
    }

    createPlan() {
      const target = this.bestPlacement();
      if (!target) return ["drop"];

      const plan = [];
      const rotationsNeeded =
        (target.rotation - this.game.current.rotation + PIECES[this.game.current.name].length) %
        PIECES[this.game.current.name].length;
      for (let i = 0; i < rotationsNeeded; i += 1) plan.push("rotate");

      const delta = target.col - this.game.current.col;
      const move = delta < 0 ? "left" : "right";
      for (let i = 0; i < Math.abs(delta); i += 1) plan.push(move);
      plan.push("drop");
      return plan;
    }

    bestPlacement() {
      const piece = this.game.current;
      let best = null;
      let bestScore = -Infinity;

      for (let rotation = 0; rotation < PIECES[piece.name].length; rotation += 1) {
        const cells = PIECES[piece.name][rotation];
        const width = Math.max(...cells.map(([, col]) => col)) + 1;
        for (let col = 0; col <= COLS - width; col += 1) {
          const candidate = { ...piece, rotation, row: 0, col };
          while (!this.game.collides(candidate, 1, 0, 0)) candidate.row += 1;
          if (this.game.collides(candidate, 0, 0, 0)) continue;
          const board = this.game.cloneBoardWithPiece(candidate);
          const score = this.scoreBoard(board);
          if (score > bestScore) {
            bestScore = score;
            best = { rotation, col };
          }
        }
      }
      return best;
    }

    scoreBoard(board) {
      const heights = [];
      let holes = 0;
      for (let col = 0; col < COLS; col += 1) {
        let seen = false;
        let height = 0;
        for (let row = 0; row < ROWS; row += 1) {
          if (board[row][col]) {
            if (!seen) height = ROWS - row;
            seen = true;
          } else if (seen) {
            holes += 1;
          }
        }
        heights.push(height);
      }
      const aggregateHeight = heights.reduce((sum, value) => sum + value, 0);
      const bumpiness = heights
        .slice(1)
        .reduce((sum, value, index) => sum + Math.abs(value - heights[index]), 0);
      const lines = board.filter((row) => row.every(Boolean)).length;
      return lines * 4.0 - holes * 0.9 - aggregateHeight * 0.08 - bumpiness * 0.25;
    }
  }

  global.TetrisRL = {
    ...(global.TetrisRL || {}),
    HeuristicAI,
  };
})(globalThis);
