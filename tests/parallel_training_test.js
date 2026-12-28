"use strict";

const assert = require("assert");
const fs = require("fs");
const path = require("path");
const vm = require("vm");

class FakeWorker {
  static created = 0;
  static active = 0;
  static maxActive = 0;

  constructor() {
    FakeWorker.created += 1;
  }

  postMessage(payload) {
    FakeWorker.active += 1;
    FakeWorker.maxActive = Math.max(FakeWorker.maxActive, FakeWorker.active);
    setTimeout(() => {
      FakeWorker.active -= 1;
      this.onmessage({
        data: {
          jobId: payload.jobId,
          experiences: [{ input: Array(22).fill(0.1), reward: 0.1, done: true, nextQ: 0 }],
          result: {
            episode: payload.episode,
            score: payload.episode * 10,
            lines: payload.episode,
            steps: 1,
            epsilon: payload.epsilon,
          },
        },
      });
    }, 5);
  }

  terminate() {}
}

const saved = new Map();
const context = {
  console,
  setTimeout,
  Worker: FakeWorker,
  navigator: { hardwareConcurrency: 5 },
  localStorage: {
    getItem(key) { return saved.get(key) || null; },
    setItem(key, value) { saved.set(key, value); },
  },
  document: {
    createElement() { return { value: "", textContent: "", disabled: false }; },
  },
};
vm.createContext(context);

for (const file of ["engine.js", "rl_env.js", "training.js", "model_testing.js"]) {
  const scriptPath = path.resolve(__dirname, "../web", file);
  vm.runInContext(fs.readFileSync(scriptPath, "utf8"), context, { filename: scriptPath });
}

async function main() {
  assert.strictEqual(context.TetrisRL.recommendedTrainingWorkers(), 4);
  const select = {
    value: "heuristic",
    options: [],
    appendChild(option) { this.options.push(option); },
  };
  const trainer = new context.TetrisRL.TrainingController(select);
  const config = {
    episodes: 8,
    maxSteps: 10,
    hiddenSize: 8,
    learningRate: 0.001,
    gamma: 0.95,
    batchSize: 2,
    replaySize: 100,
    minReplay: 2,
    targetUpdate: 2,
    epsilonStart: 1,
    epsilonEnd: 0.1,
    epsilonDecayEpisodes: 8,
    targetClip: 10,
    parallelWorkers: 0,
    trainEvery: 1,
  };

  const record = trainer.create("Parallel test agent", config);
  await trainer.start(record.id, config);

  assert.strictEqual(FakeWorker.created, 4);
  assert.strictEqual(FakeWorker.maxActive, 4);
  assert.strictEqual(record.history.length, 8);
  assert.strictEqual(trainer.episode, 8);
  assert.strictEqual(trainer.status, "Ready");
  assert.ok(trainer.episodesPerSecond > 0);

  const tester = new context.TetrisRL.ModelTestController();
  const testResult = await tester.start(record.modelData, 8, 10, 4);
  assert.strictEqual(testResult.games, 8);
  assert.strictEqual(testResult.difficulty, 4);
  assert.strictEqual(tester.status, "Complete");
  assert.strictEqual(tester.completed, 8);
  assert.strictEqual(FakeWorker.created, 8);
  const recommendation = tester.recommend(record);
  assert.ok(recommendation.config.episodes >= record.config.episodes);
  assert.match(recommendation.summary, /recommended|already match/);
  assert.ok(Array.isArray(recommendation.changes));
  assert.ok(recommendation.changes.every((change) => change.label && change.reason));

  FakeWorker.created = 0;
  FakeWorker.active = 0;
  FakeWorker.maxActive = 0;
  const thirtyWorkerConfig = {
    ...config,
    episodes: 30,
    epsilonDecayEpisodes: 30,
    parallelWorkers: 30,
  };
  const wideRecord = trainer.create("30 worker agent", thirtyWorkerConfig);
  await trainer.start(wideRecord.id, thirtyWorkerConfig);
  assert.strictEqual(FakeWorker.created, 30);
  assert.strictEqual(FakeWorker.maxActive, 30);
  assert.strictEqual(wideRecord.history.length, 30);
  console.log("Parallel browser training test passed");
}

main().catch((error) => {
  console.error(error);
  process.exit(1);
});
