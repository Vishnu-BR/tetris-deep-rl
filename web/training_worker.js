"use strict";

importScripts("engine.js?v=7", "rl_env.js?v=7");

const PIECE_NAMES = ["I", "O", "T", "S", "Z", "J", "L"];

self.onmessage = (event) => {
  const { jobId, episode, maxSteps, epsilon = 0, onlineData, targetData, mode = "train", difficulty = 3 } = event.data;
  try {
    const online = new Predictor(onlineData);
    const target = mode === "train" ? new Predictor(targetData) : null;
    const env = new self.TetrisRL.TetrisRLEnv();
    env.reset();
    env.game.setDifficulty(difficulty, true);
    const experiences = [];
    let steps = 0;

    for (; steps < maxSteps && !env.isDone(); steps += 1) {
      const action = chooseAction(env, online, epsilon);
      if (!action) break;
      const input = actionInput(env, action);
      const result = env.step(action);
      if (mode === "train") {
        const nextInputs = result.done
          ? []
          : env.getLegalActions().map((nextAction) => actionInput(env, nextAction));
        experiences.push({
          input,
          reward: result.reward,
          done: result.done,
          nextQ: maxNextQ(nextInputs, online, target),
        });
      }
    }

    self.postMessage({
      jobId,
      experiences,
      result: {
        episode,
        score: env.game.score,
        lines: env.game.lines,
        steps,
        epsilon: round(epsilon, 3),
      },
    });
  } catch (error) {
    self.postMessage({ jobId, error: error?.message || String(error) });
  }
};

class Predictor {
  constructor(data) {
    this.data = data;
  }

  predict(input) {
    const a1 = add(matVec(this.data.w1, input), this.data.b1).map(relu);
    const a2 = add(matVec(this.data.w2, a1), this.data.b2).map(relu);
    return dot(this.data.w3[0], a2) + this.data.b3[0];
  }
}

function chooseAction(env, model, epsilon) {
  const actions = env.getLegalActions();
  if (!actions.length) return null;
  if (Math.random() < epsilon) return actions[Math.floor(Math.random() * actions.length)];
  let best = actions[0];
  let bestQ = -Infinity;
  for (const action of actions) {
    const q = model.predict(actionInput(env, action));
    if (q > bestQ) {
      best = action;
      bestQ = q;
    }
  }
  return best;
}

function maxNextQ(inputs, online, target) {
  if (!inputs.length) return 0;
  let bestInput = inputs[0];
  let bestQ = -Infinity;
  for (const input of inputs) {
    const q = online.predict(input);
    if (q > bestQ) {
      bestQ = q;
      bestInput = input;
    }
  }
  return target.predict(bestInput);
}

function actionInput(env, action) {
  const features = env.candidateFeatures(action);
  return [
    features.linesCleared / 4,
    features.holes / 50,
    features.aggregateHeight / 200,
    features.maxHeight / 20,
    features.bumpiness / 80,
    action.rotation / 4,
    action.col / 9,
    env.game.level / 20,
    ...oneHot(env.game.current.name),
    ...oneHot(env.game.next.name),
  ];
}

function oneHot(name) {
  return PIECE_NAMES.map((piece) => (piece === name ? 1 : 0));
}

function matVec(matrix, vector) {
  return matrix.map((row) => dot(row, vector));
}

function dot(a, b) {
  let total = 0;
  for (let index = 0; index < a.length; index += 1) total += a[index] * b[index];
  return total;
}

function add(a, b) {
  return a.map((value, index) => value + b[index]);
}

function relu(value) {
  return value > 0 ? value : 0;
}

function round(value, places) {
  const factor = 10 ** places;
  return Math.round(value * factor) / factor;
}
