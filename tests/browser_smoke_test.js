"use strict";

const assert = require("assert");
const fs = require("fs");
const path = require("path");
const vm = require("vm");

function createContext() {
  const elements = new Map();
  const documentListeners = new Map();
  let animationCallback = null;

  function createCanvasContext() {
    return {
      beginPath() {},
      clearRect() {},
      fillRect() {},
      fillText() {},
      lineTo() {},
      moveTo() {},
      stroke() {},
      strokeRect() {},
      set fillStyle(value) {
        this._fillStyle = value;
      },
      set font(value) {
        this._font = value;
      },
      set strokeStyle(value) {
        this._strokeStyle = value;
      },
      set textAlign(value) {
        this._textAlign = value;
      },
    };
  }

  function createElement(id) {
    const listeners = new Map();
    const element = {
      id,
      dataset: {},
      textContent: "",
      width: id === "board" ? 300 : 112,
      height: id === "board" ? 600 : 112,
      classList: {
        values: new Set(),
        add(value) {
          this.values.add(value);
        },
        remove(value) {
          this.values.delete(value);
        },
        toggle(value, force) {
          if (force) this.values.add(value);
          else this.values.delete(value);
        },
        contains(value) {
          return this.values.has(value);
        },
      },
      addEventListener(type, callback) {
        listeners.set(type, callback);
      },
      dispatch(type) {
        const callback = listeners.get(type);
        if (callback) return callback({ target: this });
      },
      click() {
        const callback = listeners.get("click");
        if (callback) return callback({ target: this });
      },
      getContext() {
        return createCanvasContext();
      },
      options: ["modelSelect", "demoModelSelect", "testModelSelect"].includes(id)
        ? [
            { value: "heuristic", disabled: false, textContent: "Heuristic Baseline" },
            { value: "double-dqn", disabled: true, textContent: "Double DQN - not trained" },
          ]
        : [],
      value: ["modelSelect", "demoModelSelect"].includes(id)
        ? "heuristic"
        : id === "testModelSelect" ? "double-dqn"
          : ["humanDifficulty", "demoDifficulty", "testDifficulty"].includes(id) ? "3"
            : id === "demoSpeed" ? "2" : "",
      appendChild(child) {
        this.options.push(child);
        child.remove = () => {
          const index = this.options.indexOf(child);
          if (index >= 0) this.options.splice(index, 1);
        };
      },
    };
    return element;
  }

  const touchButtons = ["left", "rotate", "right", "down", "drop"].map((action) => {
    const element = createElement(`touch-${action}`);
    element.dataset.action = action;
    return element;
  });

  const document = {
    getElementById(id) {
      if (!elements.has(id)) elements.set(id, createElement(id));
      return elements.get(id);
    },
    addEventListener(type, callback) {
      documentListeners.set(type, callback);
    },
    querySelectorAll(selector) {
      if (selector === "[data-action]") return touchButtons;
      return [];
    },
    dispatchKeyboard(code) {
      const callback = documentListeners.get("keydown");
      if (callback) callback({ code });
    },
    createElement(tagName) {
      return createElement(tagName);
    },
  };

  const storage = new Map();

  return {
    console,
    document,
    fetch: async () => ({
      ok: true,
      async json() {
        return JSON.parse(fs.readFileSync(path.resolve(__dirname, "../web/models/dqn_model.json"), "utf8"));
      },
    }),
    requestAnimationFrame(callback) { animationCallback = callback; },
    runAnimationFrame(time) { return animationCallback?.(time); },
    setTimeout,
    localStorage: {
      getItem(key) { return storage.get(key) || null; },
      setItem(key, value) { storage.set(key, value); },
    },
    window: {},
  };
}

async function main() {
  const context = createContext();
  vm.createContext(context);
  for (const file of ["engine.js", "renderer.js", "ai_demo.js", "rl_env.js", "dqn_ai.js", "training.js", "model_testing.js", "main.js"]) {
    const scriptPath = path.resolve(__dirname, "../web", file);
    const source = fs.readFileSync(scriptPath, "utf8");
    vm.runInContext(source, context, { filename: scriptPath });
  }

  await new Promise((resolve) => setImmediate(resolve));

  const app = context.TetrisRL.app;
  const game = app.game;
  assert.strictEqual(game.board.length, 20);
  assert.strictEqual(game.board[0].length, 10);
  assert.strictEqual(game.gameOver, false);

  const modelSelect = context.document.getElementById("modelSelect");
  const dqnOption = modelSelect.options.find((option) => option.value === "double-dqn");
  assert.strictEqual(dqnOption.disabled, false);

  context.document.getElementById("startBtn").click();
  assert.strictEqual(app.running, true);

  const startCol = game.current.col;
  context.document.dispatchKeyboard("ArrowLeft");
  assert.ok(game.current.col <= startCol);

  context.document.dispatchKeyboard("ArrowUp");
  assert.ok(Number.isInteger(game.current.rotation));

  context.document.dispatchKeyboard("Space");
  assert.ok(game.score >= 0);

  context.document.dispatchKeyboard("KeyP");
  assert.strictEqual(game.paused, true);
  context.document.dispatchKeyboard("KeyP");
  assert.strictEqual(game.paused, false);

  context.document.getElementById("aiModeBtn").click();
  assert.strictEqual(app.aiMode, true);
  assert.strictEqual(game.paused, true);

  const demoModelSelect = context.document.getElementById("demoModelSelect");
  demoModelSelect.value = "double-dqn";
  context.document.getElementById("startDemoBtn").click();
  assert.strictEqual(game.paused, false);

  context.document.getElementById("trainingModeBtn").click();
  assert.strictEqual(context.document.getElementById("trainingPanel").hidden, false);
  assert.strictEqual(game.paused, true);

  context.document.getElementById("modelName").value = "Smoke Agent";
  context.document.getElementById("createModelBtn").click();
  const customId = modelSelect.value;
  assert.match(customId, /^custom-/);
  assert.ok(app.training.getRecord(customId));
  assert.ok(demoModelSelect.options.some((option) => option.value === customId));

  const tinyConfig = {
    episodesInput: 1,
    maxStepsInput: 10,
    hiddenSizeInput: 8,
    learningRateInput: 0.001,
    gammaInput: 0.95,
    batchSizeInput: 2,
    replaySizeInput: 100,
    minReplayInput: 2,
    targetUpdateInput: 2,
    epsilonStartInput: 1,
    epsilonEndInput: 0.1,
    epsilonDecayInput: 1,
    targetClipInput: 10,
  };
  for (const [id, value] of Object.entries(tinyConfig)) {
    context.document.getElementById(id).value = String(value);
  }
  await context.document.getElementById("trainBtn").click();
  assert.ok(app.training.getRecord(customId).modelData);

  context.document.getElementById("useModelBtn").click();
  assert.strictEqual(app.aiMode, true);
  assert.strictEqual(game.paused, true);
  assert.strictEqual(demoModelSelect.value, customId);
  context.document.getElementById("demoDifficulty").value = "5";
  context.document.getElementById("demoSpeed").value = "5";
  context.document.getElementById("demoSpeed").dispatch("input");
  assert.strictEqual(app.aiSpeedMultiplier, 50);
  context.document.getElementById("startDemoBtn").click();
  assert.strictEqual(game.paused, false);
  assert.strictEqual(game.difficulty, 5);
  assert.strictEqual(game.board.slice(-4).filter((row) => row.filter(Boolean).length === 9).length, 4);
  const turboStartScore = game.score;
  context.runAnimationFrame(100);
  assert.ok(game.score > turboStartScore || game.gameOver);
  context.document.getElementById("stopDemoBtn").click();
  assert.strictEqual(game.paused, true);
  assert.strictEqual(app.running, false);

  const testModelSelect = context.document.getElementById("testModelSelect");
  context.document.getElementById("testingModeBtn").click();
  assert.strictEqual(context.document.getElementById("testingPanel").hidden, false);
  assert.strictEqual(testModelSelect.value, customId);
  context.document.getElementById("testGamesInput").value = "1";
  context.document.getElementById("testMaxStepsInput").value = "10";
  await context.document.getElementById("runTestBtn").click();
  assert.strictEqual(app.testing.status, "Complete");
  assert.strictEqual(app.testing.completed, 1);
  assert.strictEqual(context.document.getElementById("testProgress").value, 100);
  const configBeforeTune = { ...app.training.getRecord(customId).config };
  context.document.getElementById("autoTuneBtn").click();
  assert.strictEqual(context.document.getElementById("autoTuneReview").hidden, false);
  assert.match(context.document.getElementById("autoTuneChanges").innerHTML, /Why/);
  assert.strictEqual(JSON.stringify(app.training.getRecord(customId).config), JSON.stringify(configBeforeTune));
  context.document.getElementById("applyAutoTuneBtn").click();
  assert.ok(app.training.getRecord(customId).config.episodes >= 50);

  const modelCountBeforeBundledTune = app.training.models.length;
  testModelSelect.value = "double-dqn";
  await context.document.getElementById("runTestBtn").click();
  assert.strictEqual(context.document.getElementById("autoTuneBtn").disabled, false);
  context.document.getElementById("autoTuneBtn").click();
  assert.strictEqual(app.training.models.length, modelCountBeforeBundledTune);
  assert.strictEqual(context.document.getElementById("autoTuneReview").hidden, false);
  context.document.getElementById("applyAutoTuneBtn").click();
  assert.strictEqual(app.training.models.length, modelCountBeforeBundledTune + 1);
  const bundledTuneCopy = app.training.getRecord(testModelSelect.value);
  assert.ok(bundledTuneCopy?.modelData);
  assert.match(bundledTuneCopy.name, /Bundled Double DQN Tuned/);

  context.document.getElementById("restartBtn").click();
  assert.strictEqual(game.board.length, 20);
  assert.strictEqual(game.gameOver, false);

  app.draw();
  assert.match(context.document.getElementById("score").textContent, /^\d+$/);
  assert.match(context.document.getElementById("lines").textContent, /^\d+$/);
  assert.match(context.document.getElementById("level").textContent, /^\d+$/);

  console.log("Browser smoke test passed");
}

main().catch((error) => {
  console.error(error);
  process.exit(1);
});
