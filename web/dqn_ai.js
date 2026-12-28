"use strict";

(function defineDqnAi(global) {
  const { COLS, PIECES, ROWS } = global.TetrisRL;
  const PIECE_NAMES = ["I", "O", "T", "S", "Z", "J", "L"];

  class BrowserDqnModel {
    constructor(modelData) {
      this.data = modelData;
    }

    predict(input) {
      const model = this.data.model;
      const a1 = add(matVec(model.w1, input), model.b1).map(relu);
      const a2 = add(matVec(model.w2, a1), model.b2).map(relu);
      return dot(model.w3[0], a2) + model.b3[0];
    }
  }

  class DqnAI {
    constructor(game) {
      this.game = game;
      this.model = null;
      this.plan = [];
      this.lastPiece = null;
      this.status = "Not loaded";
    }

    async load(modelPath) {
      if (typeof fetch !== "function") {
        this.status = "Fetch unavailable";
        return false;
      }

      const response = await fetch(modelPath, { cache: "no-store" });
      if (!response.ok) {
        this.status = "Load failed";
        return false;
      }

      return this.loadData(await response.json());
    }

    loadData(modelData) {
      if (!modelData || !modelData.model) {
        this.status = "Invalid model";
        return false;
      }
      this.model = new BrowserDqnModel(modelData);
      this.plan = [];
      this.lastPiece = null;
      this.status = "Ready";
      return true;
    }

    update() {
      if (!this.model || this.game.gameOver || this.game.paused) return;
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
      const actions = legalActions(this.game);
      if (!actions.length) return null;

      let best = actions[0];
      let bestQ = -Infinity;
      for (const action of actions) {
        const q = this.model.predict(actionInput(this.game, action));
        if (q > bestQ) {
          bestQ = q;
          best = action;
        }
      }
      return best;
    }
  }

  function legalActions(game) {
    const actions = [];
    const piece = game.current;
    for (let rotation = 0; rotation < PIECES[piece.name].length; rotation += 1) {
      const cells = PIECES[piece.name][rotation];
      const width = Math.max(...cells.map(([, col]) => col)) + 1;
      for (let col = 0; col <= COLS - width; col += 1) {
        const candidate = { ...piece, rotation, row: 0, col };
        const landingRow = findLandingRow(game, candidate);
        if (landingRow !== null) actions.push({ rotation, col, landingRow });
      }
    }
    return actions;
  }

  function actionInput(game, action) {
    const features = candidateFeatures(game, action);
    return [
      features.linesCleared / 4,
      features.holes / 50,
      features.aggregateHeight / 200,
      features.maxHeight / 20,
      features.bumpiness / 80,
      action.rotation / 4,
      action.col / 9,
      game.level / 20,
      ...oneHot(game.current.name),
      ...oneHot(game.next.name),
    ];
  }

  function candidateFeatures(game, action) {
    const board = simulateBoard(game, action);
    const heights = columnHeights(board);
    return {
      linesCleared: countFullLines(board),
      holes: countHoles(board, heights),
      aggregateHeight: heights.reduce((sum, value) => sum + value, 0),
      maxHeight: Math.max(...heights),
      bumpiness: heights.slice(1).reduce((sum, value, index) => sum + Math.abs(value - heights[index]), 0),
    };
  }

  function simulateBoard(game, action) {
    const piece = { ...game.current, rotation: action.rotation, col: action.col, row: action.landingRow };
    return game.cloneBoardWithPiece(piece);
  }

  function findLandingRow(game, piece) {
    const candidate = { ...piece, row: 0 };
    if (game.collides(candidate, 0, 0, 0)) return null;
    while (!game.collides(candidate, 1, 0, 0)) candidate.row += 1;
    return candidate.row;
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

  function oneHot(pieceName) {
    return PIECE_NAMES.map((name) => (name === pieceName ? 1 : 0));
  }

  function matVec(matrix, vector) {
    return matrix.map((row) => dot(row, vector));
  }

  function dot(a, b) {
    let total = 0;
    for (let i = 0; i < a.length; i += 1) total += a[i] * b[i];
    return total;
  }

  function add(a, b) {
    return a.map((value, index) => value + b[index]);
  }

  function relu(value) {
    return value > 0 ? value : 0;
  }

  global.TetrisRL = {
    ...(global.TetrisRL || {}),
    BrowserDqnModel,
    DqnAI,
  };
})(globalThis);
