"use strict";

(function defineRenderer(global) {
  const { BLOCK, COLORS, COLS, PIECES, ROWS } = global.TetrisRL;

  class Renderer {
    constructor(game) {
      this.game = game;
      this.canvas = document.getElementById("board");
      this.ctx = this.canvas.getContext("2d");
      this.nextCanvas = document.getElementById("nextPiece");
      this.nextCtx = this.nextCanvas.getContext("2d");
    }

    draw() {
      this.ctx.clearRect(0, 0, this.canvas.width, this.canvas.height);
      this.drawGrid();
      this.drawBoard();
      if (!this.game.gameOver) this.drawPiece(this.game.current, this.ctx, BLOCK);
      this.drawNext();
      if (this.game.gameOver) this.overlay("Game Over");
      else if (this.game.paused) this.overlay("Paused");
    }

    drawGrid() {
      this.ctx.fillStyle = "#0b0f14";
      this.ctx.fillRect(0, 0, this.canvas.width, this.canvas.height);
      this.ctx.strokeStyle = "#18212c";
      for (let x = 0; x <= COLS; x += 1) {
        this.ctx.beginPath();
        this.ctx.moveTo(x * BLOCK, 0);
        this.ctx.lineTo(x * BLOCK, ROWS * BLOCK);
        this.ctx.stroke();
      }
      for (let y = 0; y <= ROWS; y += 1) {
        this.ctx.beginPath();
        this.ctx.moveTo(0, y * BLOCK);
        this.ctx.lineTo(COLS * BLOCK, y * BLOCK);
        this.ctx.stroke();
      }
    }

    drawBoard() {
      for (let row = 0; row < ROWS; row += 1) {
        for (let col = 0; col < COLS; col += 1) {
          const name = this.game.board[row][col];
          if (name) this.drawBlock(this.ctx, col * BLOCK, row * BLOCK, BLOCK, COLORS[name]);
        }
      }
    }

    drawPiece(piece, ctx, size) {
      for (const [row, col] of this.game.cells(piece)) {
        if (row >= 0) this.drawBlock(ctx, col * size, row * size, size, COLORS[piece.name]);
      }
    }

    drawNext() {
      this.nextCtx.clearRect(0, 0, this.nextCanvas.width, this.nextCanvas.height);
      this.nextCtx.fillStyle = "#111720";
      this.nextCtx.fillRect(0, 0, this.nextCanvas.width, this.nextCanvas.height);
      const cells = PIECES[this.game.next.name][0];
      const size = 24;
      const minCol = Math.min(...cells.map(([, col]) => col));
      const maxCol = Math.max(...cells.map(([, col]) => col));
      const maxRow = Math.max(...cells.map(([row]) => row));
      const offsetX = (this.nextCanvas.width - (maxCol - minCol + 1) * size) / 2;
      const offsetY = (this.nextCanvas.height - (maxRow + 1) * size) / 2;
      for (const [row, col] of cells) {
        this.drawBlock(
          this.nextCtx,
          offsetX + (col - minCol) * size,
          offsetY + row * size,
          size,
          COLORS[this.game.next.name]
        );
      }
    }

    drawBlock(ctx, x, y, size, color) {
      ctx.fillStyle = color;
      ctx.fillRect(x + 1, y + 1, size - 2, size - 2);
      ctx.fillStyle = "rgba(255,255,255,0.22)";
      ctx.fillRect(x + 4, y + 4, size - 8, 4);
      ctx.strokeStyle = "rgba(0,0,0,0.35)";
      ctx.strokeRect(x + 1.5, y + 1.5, size - 3, size - 3);
    }

    overlay(text) {
      this.ctx.fillStyle = "rgba(5, 8, 12, 0.72)";
      this.ctx.fillRect(0, 0, this.canvas.width, this.canvas.height);
      this.ctx.fillStyle = "#f4f7fb";
      this.ctx.font = "700 34px system-ui";
      this.ctx.textAlign = "center";
      this.ctx.fillText(text, this.canvas.width / 2, this.canvas.height / 2);
    }
  }

  global.TetrisRL = {
    ...(global.TetrisRL || {}),
    Renderer,
  };
})(globalThis);
