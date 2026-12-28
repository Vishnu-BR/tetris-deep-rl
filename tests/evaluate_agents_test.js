"use strict";

const assert = require("assert");

const {
  chooseDqnAction,
  chooseHeuristicAction,
  runEpisode,
  summarize,
} = require("../scripts/evaluate_agents");
const { loadTetrisRL } = require("../scripts/load_tetris_rl");
const { MLP, actionInput } = require("../scripts/train_dqn");

const { TetrisRLEnv } = loadTetrisRL();
const env = new TetrisRLEnv();
env.reset();

const actions = env.getLegalActions();
assert.ok(actions.length > 0);

const heuristicAction = chooseHeuristicAction(env, actions);
assert.ok(actions.includes(heuristicAction));

const model = new MLP(actionInput(env, actions[0]).length, 8);
const dqnAction = chooseDqnAction(env, actions, model);
assert.ok(actions.includes(dqnAction));

const randomResult = runEpisode(TetrisRLEnv, "random", 10);
assert.ok(randomResult.steps > 0);
assert.ok(Number.isFinite(randomResult.score));
assert.ok(Number.isFinite(randomResult.lines));

const heuristicResult = runEpisode(TetrisRLEnv, "heuristic", 10);
assert.ok(heuristicResult.steps > 0);
assert.ok(Number.isFinite(heuristicResult.score));
assert.ok(Number.isFinite(heuristicResult.lines));

const dqnResult = runEpisode(TetrisRLEnv, "dqn", 10, model);
assert.ok(dqnResult.steps > 0);
assert.ok(Number.isFinite(dqnResult.score));
assert.ok(Number.isFinite(dqnResult.lines));

const summary = summarize([randomResult, heuristicResult, dqnResult]);
assert.strictEqual(summary.games, 3);
assert.ok(Number.isFinite(summary.avgScore));
assert.ok(Number.isFinite(summary.avgLines));
assert.ok(summary.survivalRate.endsWith("%"));

console.log("Evaluation test passed");
