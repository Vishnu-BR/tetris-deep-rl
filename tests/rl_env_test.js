"use strict";

const assert = require("assert");
const fs = require("fs");
const path = require("path");
const vm = require("vm");

const context = { console };
vm.createContext(context);

for (const file of ["engine.js", "rl_env.js"]) {
  const scriptPath = path.resolve(__dirname, "../web", file);
  const source = fs.readFileSync(scriptPath, "utf8");
  vm.runInContext(source, context, { filename: scriptPath });
}

const { TetrisRLEnv } = context.TetrisRL;
const env = new TetrisRLEnv();

const initialState = env.reset();
assert.strictEqual(initialState.board.length, 20);
assert.strictEqual(initialState.board[0].length, 10);
assert.strictEqual(initialState.gameOver, false);

const normalDropMs = env.game.dropMs;
env.game.setDifficulty(4, true);
assert.strictEqual(env.game.difficulty, 4);
assert.ok(env.game.dropMs < normalDropMs);
assert.strictEqual(env.game.board.slice(-2).filter((row) => row.filter(Boolean).length === 9).length, 2);
env.game.setDifficulty(1, true);
assert.strictEqual(env.game.board.flat().filter(Boolean).length, 0);
assert.ok(env.game.dropMs > normalDropMs);
env.reset();

const legalActions = env.getLegalActions();
assert.ok(legalActions.length > 0);
assert.ok(Number.isInteger(legalActions[0].rotation));
assert.ok(Number.isInteger(legalActions[0].col));
assert.ok(Number.isInteger(legalActions[0].landingRow));

const features = env.candidateFeatures(legalActions[0]);
assert.ok(Number.isFinite(features.linesCleared));
assert.ok(Number.isFinite(features.holes));
assert.ok(Number.isFinite(features.aggregateHeight));
assert.ok(Number.isFinite(features.maxHeight));
assert.ok(Number.isFinite(features.bumpiness));

const result = env.step(legalActions[0]);
assert.strictEqual(result.state.board.length, 20);
assert.strictEqual(typeof result.reward, "number");
assert.strictEqual(typeof result.done, "boolean");
assert.strictEqual(typeof result.info.score, "number");

const invalidEnv = new TetrisRLEnv();
invalidEnv.reset();
const invalidResult = invalidEnv.step({ rotation: 99, col: 99 });
assert.strictEqual(invalidResult.done, true);
assert.strictEqual(invalidResult.reward, -10);
assert.strictEqual(invalidResult.info.reason, "illegal_action");

const episodeEnv = new TetrisRLEnv();
episodeEnv.reset();
let steps = 0;
while (!episodeEnv.isDone() && steps < 50) {
  const actions = episodeEnv.getLegalActions();
  assert.ok(actions.length > 0);
  const action = actions[Math.floor(Math.random() * actions.length)];
  episodeEnv.step(action);
  steps += 1;
}
assert.ok(steps > 0);

console.log("RL env test passed");
