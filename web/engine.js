"use strict";

(function defineEngine(global) {
  const COLS = 10;
  const ROWS = 20;
  const BLOCK = 30;
  const COLORS = {
    I: "#38bdf8",
    O: "#facc15",
    T: "#c084fc",
    S: "#34d399",
    Z: "#fb7185",
    J: "#60a5fa",
    L: "#fb923c",
    G: "#64748b",
  };

  const DIFFICULTIES = {
    1: { label: "Relaxed", gravity: 1.6, garbageRows: 0 },
    2: { label: "Easy", gravity: 1.25, garbageRows: 0 },
    3: { label: "Normal", gravity: 1, garbageRows: 0 },
    4: { label: "Hard", gravity: 0.75, garbageRows: 2 },
    5: { label: "Expert", gravity: 0.55, garbageRows: 4 },
  };

  const SHAPES = {
    I: [[0, 0], [0, 1], [0, 2], [0, 3]],
    O: [[0, 0], [0, 1], [1, 0], [1, 1]],
    T: [[0, 0], [0, 1], [0, 2], [1, 1]],
    S: [[0, 1], [0, 2], [1, 0], [1, 1]],
    Z: [[0, 0], [0, 1], [1, 1], [1, 2]],
    J: [[0, 0], [1, 0], [1, 1], [1, 2]],
    L: [[0, 2], [1, 0], [1, 1], [1, 2]],
  };

  const PIECE_NAMES = Object.keys(SHAPES);

  function normalize(cells) {
    const minRow = Math.min(...cells.map(([row]) => row));
    const minCol = Math.min(...cells.map(([, col]) => col));
    return cells
      .map(([row, col]) => [row - minRow, col - minCol])
      .sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  }

  function rotations(base) {
    const result = [];
    let current = normalize(base);
    for (let i = 0; i < 4; i += 1) {
      const key = JSON.stringify(current);
      if (!result.some((cells) => JSON.stringify(cells) === key)) {
        result.push(current);
      }
      const maxRow = Math.max(...current.map(([row]) => row));
      current = normalize(current.map(([row, col]) => [col, maxRow - row]));
    }
    return result;
  }

  const PIECES = Object.fromEntries(
    PIECE_NAMES.map((name) => [name, rotations(SHAPES[name])])
  );

  class TetrisGame {
    constructor() {
      this.reset();
    }

    reset() {
      this.difficulty = clampDifficulty(this.difficulty || 3);
      this.board = Array.from({ length: ROWS }, () => Array(COLS).fill(""));
      this.score = 0;
      this.lines = 0;
      this.level = 1;
      this.dropMs = 800;
      this.gameOver = false;
      this.paused = false;
      this.addStartingGarbage();
      this.current = this.createPiece();
      this.next = this.createPiece();
      this.updateDifficulty();
      if (this.collides(this.current, 0, 0)) this.gameOver = true;
    }

    setDifficulty(value, resetGame = true) {
      this.difficulty = clampDifficulty(value);
      if (resetGame) this.reset();
      else this.updateDifficulty();
      return DIFFICULTIES[this.difficulty];
    }

    addStartingGarbage() {
      const rows = DIFFICULTIES[this.difficulty].garbageRows;
      let previousHole = -1;
      for (let index = 0; index < rows; index += 1) {
        let hole = Math.floor(Math.random() * COLS);
        if (hole === previousHole) hole = (hole + 1) % COLS;
        previousHole = hole;
        const row = Array(COLS).fill("G");
        row[hole] = "";
        this.board[ROWS - rows + index] = row;
      }
    }

    createPiece() {
      const name = PIECE_NAMES[Math.floor(Math.random() * PIECE_NAMES.length)];
      return { name, rotation: 0, row: 0, col: 3 };
    }

    cells(piece = this.current, rowDelta = 0, colDelta = 0, rotationDelta = 0) {
      const pieceRotations = PIECES[piece.name];
      const rotation = (piece.rotation + rotationDelta + pieceRotations.length) % pieceRotations.length;
      return pieceRotations[rotation].map(([row, col]) => [
        piece.row + row + rowDelta,
        piece.col + col + colDelta,
      ]);
    }

    collides(piece = this.current, rowDelta = 0, colDelta = 0, rotationDelta = 0) {
      return this.cells(piece, rowDelta, colDelta, rotationDelta).some(([row, col]) => {
        return col < 0 || col >= COLS || row >= ROWS || (row >= 0 && this.board[row][col]);
      });
    }

    move(colDelta) {
      if (this.gameOver || this.paused || this.collides(this.current, 0, colDelta, 0)) return false;
      this.current.col += colDelta;
      return true;
    }

    rotate() {
      if (this.gameOver || this.paused) return false;
      const kicks = [0, -1, 1, -2, 2];
      for (const kick of kicks) {
        if (!this.collides(this.current, 0, kick, 1)) {
          this.current.col += kick;
          this.current.rotation = (this.current.rotation + 1) % PIECES[this.current.name].length;
          return true;
        }
      }
      return false;
    }

    softDrop() {
      if (this.gameOver || this.paused) return false;
      if (!this.collides(this.current, 1, 0, 0)) {
        this.current.row += 1;
        this.score += 1;
        return true;
      }
      this.lockPiece();
      return false;
    }

    hardDrop() {
      if (this.gameOver || this.paused) return;
      let distance = 0;
      while (!this.collides(this.current, 1, 0, 0)) {
        this.current.row += 1;
        distance += 1;
      }
      this.score += distance * 2;
      this.lockPiece();
    }

    tick() {
      if (!this.gameOver && !this.paused) this.softDrop();
    }

    lockPiece() {
      for (const [row, col] of this.cells()) {
        if (row < 0) {
          this.gameOver = true;
          return;
        }
        this.board[row][col] = this.current.name;
      }

      const cleared = this.clearLines();
      this.addLineScore(cleared);
      this.current = this.next;
      this.current.row = 0;
      this.current.col = 3;
      this.next = this.createPiece();
      if (this.collides(this.current, 0, 0, 0)) this.gameOver = true;
    }

    clearLines() {
      const remaining = this.board.filter((row) => row.some((cell) => !cell));
      const cleared = ROWS - remaining.length;
      while (remaining.length < ROWS) remaining.unshift(Array(COLS).fill(""));
      this.board = remaining;
      this.lines += cleared;
      this.updateDifficulty();
      return cleared;
    }

    addLineScore(cleared) {
      const points = [0, 100, 300, 500, 800][cleared] || 0;
      this.score += points * this.level;
      this.updateDifficulty();
    }

    updateDifficulty() {
      this.level = Math.floor(this.score / 5000) + 1;
      const baseDropMs = Math.max(90, 800 - (this.level - 1) * 70);
      this.dropMs = Math.max(50, Math.round(baseDropMs * DIFFICULTIES[this.difficulty].gravity));
    }

    cloneBoardWithPiece(piece) {
      const copy = this.board.map((row) => row.slice());
      for (const [row, col] of this.cells(piece)) {
        if (row >= 0 && row < ROWS && col >= 0 && col < COLS) copy[row][col] = piece.name;
      }
      return copy;
    }
  }

  function clampDifficulty(value) {
    const number = Number(value);
    return Number.isFinite(number) ? Math.max(1, Math.min(5, Math.round(number))) : 3;
  }

  global.TetrisRL = {
    ...(global.TetrisRL || {}),
    BLOCK,
    COLORS,
    COLS,
    DIFFICULTIES,
    PIECE_NAMES,
    PIECES,
    ROWS,
    TetrisGame,
  };
})(globalThis);
