"use strict";

const fs = require("fs");
const path = require("path");

const { loadTetrisRL } = require("./load_tetris_rl");

const PIECES = ["I", "O", "T", "S", "Z", "J", "L"];

class ReplayBuffer {
  constructor(capacity) {
    this.capacity = capacity;
    this.items = [];
    this.index = 0;
  }

  push(item) {
    if (this.items.length < this.capacity) this.items.push(item);
    else this.items[this.index] = item;
    this.index = (this.index + 1) % this.capacity;
  }

  sample(size) {
    const batch = [];
    for (let i = 0; i < size; i += 1) {
      batch.push(this.items[Math.floor(Math.random() * this.items.length)]);
    }
    return batch;
  }

  get length() {
    return this.items.length;
  }
}

class MLP {
  constructor(inputSize, hiddenSize = 64) {
    this.inputSize = inputSize;
    this.hiddenSize = hiddenSize;
    this.w1 = randomMatrix(hiddenSize, inputSize);
    this.b1 = Array(hiddenSize).fill(0);
    this.w2 = randomMatrix(hiddenSize, hiddenSize);
    this.b2 = Array(hiddenSize).fill(0);
    this.w3 = randomMatrix(1, hiddenSize);
    this.b3 = [0];
  }

  clone() {
    const copy = new MLP(this.inputSize, this.hiddenSize);
    copy.load(this.toJSON());
    return copy;
  }

  copyFrom(other) {
    this.load(other.toJSON());
  }

  predict(input) {
    return this.forward(input).output;
  }

  forward(input) {
    const z1 = add(matVec(this.w1, input), this.b1);
    const a1 = z1.map(relu);
    const z2 = add(matVec(this.w2, a1), this.b2);
    const a2 = z2.map(relu);
    const output = dot(this.w3[0], a2) + this.b3[0];
    return { input, z1, a1, z2, a2, output };
  }

  train(input, target, lr) {
    const cache = this.forward(input);
    const error = cache.output - target;
    const gradOutput = Math.max(-10, Math.min(10, error));
    const previousW3 = this.w3[0].slice();
    const previousW2 = this.w2.map((row) => row.slice());

    for (let j = 0; j < this.hiddenSize; j += 1) {
      this.w3[0][j] -= lr * gradOutput * cache.a2[j];
    }
    this.b3[0] -= lr * gradOutput;

    const gradA2 = previousW3.map((weight) => gradOutput * weight);
    const gradZ2 = gradA2.map((value, index) => value * reluGrad(cache.z2[index]));

    for (let row = 0; row < this.hiddenSize; row += 1) {
      for (let col = 0; col < this.hiddenSize; col += 1) {
        this.w2[row][col] -= lr * gradZ2[row] * cache.a1[col];
      }
      this.b2[row] -= lr * gradZ2[row];
    }

    const gradA1 = Array(this.hiddenSize).fill(0);
    for (let col = 0; col < this.hiddenSize; col += 1) {
      for (let row = 0; row < this.hiddenSize; row += 1) {
        gradA1[col] += gradZ2[row] * previousW2[row][col];
      }
    }
    const gradZ1 = gradA1.map((value, index) => value * reluGrad(cache.z1[index]));

    for (let row = 0; row < this.hiddenSize; row += 1) {
      for (let col = 0; col < this.inputSize; col += 1) {
        this.w1[row][col] -= lr * gradZ1[row] * cache.input[col];
      }
      this.b1[row] -= lr * gradZ1[row];
    }

    return error * error;
  }

  toJSON() {
    return {
      inputSize: this.inputSize,
      hiddenSize: this.hiddenSize,
      w1: this.w1,
      b1: this.b1,
      w2: this.w2,
      b2: this.b2,
      w3: this.w3,
      b3: this.b3,
    };
  }

  load(data) {
    this.inputSize = data.inputSize;
    this.hiddenSize = data.hiddenSize;
    this.w1 = data.w1.map((row) => row.slice());
    this.b1 = data.b1.slice();
    this.w2 = data.w2.map((row) => row.slice());
    this.b2 = data.b2.slice();
    this.w3 = data.w3.map((row) => row.slice());
    this.b3 = data.b3.slice();
  }
}

function actionInput(env, action) {
  const features = env.candidateFeatures(action);
  const currentPiece = oneHot(env.game.current.name);
  const nextPiece = oneHot(env.game.next.name);
  return [
    features.linesCleared / 4,
    features.holes / 50,
    features.aggregateHeight / 200,
    features.maxHeight / 20,
    features.bumpiness / 80,
    action.rotation / 4,
    action.col / 9,
    env.game.level / 20,
    ...currentPiece,
    ...nextPiece,
  ];
}

function chooseAction(env, model, epsilon) {
  const actions = env.getLegalActions();
  if (actions.length === 0) return null;
  if (Math.random() < epsilon) return actions[Math.floor(Math.random() * actions.length)];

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

function maxNextQ(env, onlineModel, targetModel) {
  const actions = env.getLegalActions();
  if (env.isDone() || actions.length === 0) return 0;

  let bestAction = actions[0];
  let bestOnlineQ = -Infinity;
  for (const action of actions) {
    const q = onlineModel.predict(actionInput(env, action));
    if (q > bestOnlineQ) {
      bestOnlineQ = q;
      bestAction = action;
    }
  }

  return targetModel.predict(actionInput(env, bestAction));
}

function maxNextQFromInputs(nextInputs, onlineModel, targetModel) {
  if (!nextInputs.length) return 0;

  let bestInput = nextInputs[0];
  let bestOnlineQ = -Infinity;
  for (const input of nextInputs) {
    const q = onlineModel.predict(input);
    if (q > bestOnlineQ) {
      bestOnlineQ = q;
      bestInput = input;
    }
  }

  return targetModel.predict(bestInput);
}

function trainDqn(options = {}) {
  const config = {
    episodes: options.episodes ?? 100,
    maxSteps: options.maxSteps ?? 500,
    gamma: options.gamma ?? 0.99,
    learningRate: options.learningRate ?? 0.0003,
    batchSize: options.batchSize ?? 32,
    replaySize: options.replaySize ?? 10000,
    minReplay: options.minReplay ?? 200,
    targetUpdate: options.targetUpdate ?? 250,
    epsilonStart: options.epsilonStart ?? 1.0,
    epsilonEnd: options.epsilonEnd ?? 0.05,
    epsilonDecayEpisodes: options.epsilonDecayEpisodes ?? 80,
    hiddenSize: options.hiddenSize ?? 64,
    targetClip: options.targetClip ?? 20,
    savePath: options.savePath ?? path.resolve(__dirname, "../models/dqn_model.json"),
  };

  const { TetrisRLEnv } = loadTetrisRL();
  const inputSize = 22;
  const online = new MLP(inputSize, config.hiddenSize);
  const target = online.clone();
  const bestModel = online.clone();
  const replay = new ReplayBuffer(config.replaySize);
  const history = [];
  let globalStep = 0;
  let bestScore = -Infinity;

  for (let episode = 1; episode <= config.episodes; episode += 1) {
    const env = new TetrisRLEnv();
    env.reset();
    const epsilon = Math.max(
      config.epsilonEnd,
      config.epsilonStart
        - (episode / config.epsilonDecayEpisodes) * (config.epsilonStart - config.epsilonEnd)
    );
    let lossSum = 0;
    let lossCount = 0;
    let steps = 0;

    for (; steps < config.maxSteps && !env.isDone(); steps += 1) {
      const action = chooseAction(env, online, epsilon);
      if (!action) break;

      const input = actionInput(env, action);
      const result = env.step(action);
      const nextInputs = result.done
        ? []
        : env.getLegalActions().map((nextAction) => actionInput(env, nextAction));
      replay.push({
        input,
        reward: result.reward,
        done: result.done,
        nextInputs,
      });

      if (replay.length >= config.minReplay) {
        const batch = replay.sample(config.batchSize);
        for (const sample of batch) {
          const nextQ = maxNextQFromInputs(sample.nextInputs, online, target);
          const unclipped = sample.reward + (sample.done ? 0 : config.gamma * nextQ);
          const expected = Math.max(-config.targetClip, Math.min(config.targetClip, unclipped));
          lossSum += online.train(sample.input, expected, config.learningRate);
          lossCount += 1;
        }
      }

      globalStep += 1;
      if (globalStep % config.targetUpdate === 0) target.copyFrom(online);
    }

    const record = {
      episode,
      score: env.game.score,
      lines: env.game.lines,
      steps,
      epsilon: Math.round(epsilon * 1000) / 1000,
      avgLoss: lossCount ? Math.round((lossSum / lossCount) * 100000) / 100000 : 0,
    };
    history.push(record);
    if (record.score > bestScore) {
      bestScore = record.score;
      bestModel.copyFrom(online);
    }

    if (episode === 1 || episode % 10 === 0 || episode === config.episodes) {
      console.log(
        `episode=${episode} score=${record.score} lines=${record.lines} epsilon=${record.epsilon} avg_loss=${record.avgLoss}`
      );
    }
  }

  saveModel(config.savePath, bestModel, config, history);
  return { model: bestModel, config, history, savePath: config.savePath };
}

function saveModel(savePath, model, config, history) {
  fs.mkdirSync(path.dirname(savePath), { recursive: true });
  fs.writeFileSync(
    savePath,
    JSON.stringify(
      {
        type: "feature-double-dqn",
        createdAt: new Date().toISOString(),
        config,
        history,
        model: model.toJSON(),
        inputDescription: [
          "linesCleared/4",
          "holes/50",
          "aggregateHeight/200",
          "maxHeight/20",
          "bumpiness/80",
          "rotation/4",
          "col/9",
          "level/20",
          "currentPiece one-hot I,O,T,S,Z,J,L",
          "nextPiece one-hot I,O,T,S,Z,J,L",
        ],
      },
      null,
      2
    )
  );
}

function loadModel(modelPath) {
  const data = JSON.parse(fs.readFileSync(modelPath, "utf8"));
  const model = new MLP(data.model.inputSize, data.model.hiddenSize);
  model.load(data.model);
  return { data, model };
}

function oneHot(pieceName) {
  return PIECES.map((name) => (name === pieceName ? 1 : 0));
}

function parseArgs(argv) {
  const args = {};
  for (const arg of argv.slice(2)) {
    if (arg.startsWith("--episodes=")) args.episodes = Number(arg.split("=")[1]);
    else if (arg.startsWith("--max-steps=")) args.maxSteps = Number(arg.split("=")[1]);
    else if (arg.startsWith("--save=")) args.savePath = path.resolve(arg.split("=")[1]);
    else if (arg.startsWith("--batch-size=")) args.batchSize = Number(arg.split("=")[1]);
    else if (arg.startsWith("--hidden-size=")) args.hiddenSize = Number(arg.split("=")[1]);
    else if (arg.startsWith("--learning-rate=")) args.learningRate = Number(arg.split("=")[1]);
    else if (arg.startsWith("--target-clip=")) args.targetClip = Number(arg.split("=")[1]);
  }
  return args;
}

function randomMatrix(rows, cols) {
  const scale = Math.sqrt(2 / cols);
  return Array.from({ length: rows }, () =>
    Array.from({ length: cols }, () => (Math.random() * 2 - 1) * scale)
  );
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

function reluGrad(value) {
  return value > 0 ? 1 : 0;
}

function main() {
  const result = trainDqn(parseArgs(process.argv));
  console.log(`saved_model=${result.savePath}`);
}

if (require.main === module) {
  main();
}

module.exports = {
  MLP,
  ReplayBuffer,
  actionInput,
  chooseAction,
  loadModel,
  maxNextQ,
  maxNextQFromInputs,
  trainDqn,
};
