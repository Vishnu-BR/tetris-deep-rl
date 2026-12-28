"use strict";

const fs = require("fs");
const path = require("path");

const { actionInput, loadModel } = require("./train_dqn");
const { loadTetrisRL } = require("./load_tetris_rl");

function chooseRandomAction(actions) {
  return actions[Math.floor(Math.random() * actions.length)];
}

function chooseHeuristicAction(env, actions) {
  let bestAction = actions[0];
  let bestScore = -Infinity;

  for (const action of actions) {
    const features = env.candidateFeatures(action);
    const score =
      features.linesCleared * 4.0
      - features.holes * 0.9
      - features.aggregateHeight * 0.08
      - features.maxHeight * 0.1
      - features.bumpiness * 0.25;

    if (score > bestScore) {
      bestScore = score;
      bestAction = action;
    }
  }

  return bestAction;
}

function chooseDqnAction(env, actions, model) {
  let bestAction = actions[0];
  let bestQ = -Infinity;

  for (const action of actions) {
    const q = model.predict(actionInput(env, action));
    if (q > bestQ) {
      bestQ = q;
      bestAction = action;
    }
  }

  return bestAction;
}

function runEpisode(TetrisRLEnv, agentName, maxSteps, model = null) {
  const env = new TetrisRLEnv();
  env.reset();
  let steps = 0;
  let totalReward = 0;

  while (!env.isDone() && steps < maxSteps) {
    const actions = env.getLegalActions();
    if (actions.length === 0) break;

    let action;
    if (agentName === "heuristic") action = chooseHeuristicAction(env, actions);
    else if (agentName === "dqn") action = chooseDqnAction(env, actions, model);
    else action = chooseRandomAction(actions);
    const result = env.step(action);
    totalReward += result.reward;
    steps += 1;
  }

  return {
    score: env.game.score,
    lines: env.game.lines,
    level: env.game.level,
    steps,
    totalReward,
    survivedMaxSteps: steps >= maxSteps && !env.isDone(),
  };
}

function summarize(results) {
  const count = results.length;
  const sum = (key) => results.reduce((total, result) => total + result[key], 0);
  const max = (key) => Math.max(...results.map((result) => result[key]));
  const survived = results.filter((result) => result.survivedMaxSteps).length;

  return {
    games: count,
    avgScore: Math.round(sum("score") / count),
    bestScore: max("score"),
    avgLines: Math.round((sum("lines") / count) * 10) / 10,
    bestLines: max("lines"),
    avgSteps: Math.round(sum("steps") / count),
    bestSteps: max("steps"),
    avgReward: Math.round((sum("totalReward") / count) * 100) / 100,
    survivedMaxSteps: survived,
    survivalRate: `${Math.round((survived / count) * 100)}%`,
  };
}

function printSummary(name, summary) {
  console.log(`\n${name}`);
  console.log("-".repeat(name.length));
  console.log(`games=${summary.games}`);
  console.log(`avg_score=${summary.avgScore}`);
  console.log(`best_score=${summary.bestScore}`);
  console.log(`avg_lines=${summary.avgLines}`);
  console.log(`best_lines=${summary.bestLines}`);
  console.log(`avg_steps=${summary.avgSteps}`);
  console.log(`best_steps=${summary.bestSteps}`);
  console.log(`avg_reward=${summary.avgReward}`);
  console.log(`survived_max_steps=${summary.survivedMaxSteps}`);
  console.log(`survival_rate=${summary.survivalRate}`);
}

function parseArgs(argv) {
  const args = {
    games: 25,
    maxSteps: 500,
    modelPath: path.resolve(__dirname, "../models/dqn_model.json"),
  };

  for (const arg of argv.slice(2)) {
    if (arg.startsWith("--games=")) args.games = Number(arg.split("=")[1]);
    else if (arg.startsWith("--max-steps=")) args.maxSteps = Number(arg.split("=")[1]);
    else if (arg.startsWith("--model=")) args.modelPath = path.resolve(arg.split("=")[1]);
    else if (arg === "--no-dqn") args.noDqn = true;
  }

  if (!Number.isInteger(args.games) || args.games <= 0) {
    throw new Error("--games must be a positive integer");
  }
  if (!Number.isInteger(args.maxSteps) || args.maxSteps <= 0) {
    throw new Error("--max-steps must be a positive integer");
  }

  return args;
}

function main() {
  const { games, maxSteps, modelPath, noDqn } = parseArgs(process.argv);
  const { TetrisRLEnv } = loadTetrisRL();
  const agents = ["random", "heuristic"];
  let dqnModel = null;

  if (!noDqn) {
    if (fs.existsSync(modelPath)) {
      dqnModel = loadModel(modelPath).model;
      agents.push("dqn");
    } else {
      console.warn(`Skipping dqn: model not found at ${modelPath}`);
    }
  }

  for (const agent of agents) {
    const results = [];
    for (let game = 0; game < games; game += 1) {
      results.push(runEpisode(TetrisRLEnv, agent, maxSteps, dqnModel));
    }
    printSummary(agent, summarize(results));
  }
}

if (require.main === module) {
  main();
}

module.exports = {
  chooseHeuristicAction,
  chooseDqnAction,
  chooseRandomAction,
  loadTetrisRL,
  runEpisode,
  summarize,
};
