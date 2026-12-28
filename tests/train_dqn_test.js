"use strict";

const assert = require("assert");
const fs = require("fs");
const os = require("os");
const path = require("path");

const { loadTetrisRL } = require("../scripts/load_tetris_rl");
const { actionInput, loadModel, trainDqn } = require("../scripts/train_dqn");

const savePath = path.join(os.tmpdir(), "tetris_dqn_smoke_model.json");
if (fs.existsSync(savePath)) fs.unlinkSync(savePath);

const result = trainDqn({
  episodes: 2,
  maxSteps: 8,
  batchSize: 4,
  hiddenSize: 8,
  learningRate: 0.001,
  minReplay: 2,
  replaySize: 50,
  targetUpdate: 5,
  savePath,
});

assert.strictEqual(result.history.length, 2);
assert.ok(fs.existsSync(savePath));

const { model, data } = loadModel(savePath);
assert.strictEqual(data.type, "feature-double-dqn");

const { TetrisRLEnv } = loadTetrisRL();
const env = new TetrisRLEnv();
env.reset();
const action = env.getLegalActions()[0];
const q = model.predict(actionInput(env, action));
assert.ok(Number.isFinite(q));

console.log("DQN trainer smoke test passed");
