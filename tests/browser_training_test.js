"use strict";

const assert = require("assert");
const fs = require("fs");
const path = require("path");
const vm = require("vm");

const saved = new Map();
const context = {
  console,
  setTimeout,
  localStorage: {
    getItem(key) { return saved.get(key) || null; },
    setItem(key, value) { saved.set(key, value); },
  },
  document: {
    createElement() {
      return { value: "", textContent: "", disabled: false };
    },
  },
};
vm.createContext(context);

for (const file of ["engine.js", "rl_env.js", "dqn_ai.js", "training.js"]) {
  const scriptPath = path.resolve(__dirname, "../web", file);
  vm.runInContext(fs.readFileSync(scriptPath, "utf8"), context, { filename: scriptPath });
}

async function main() {
  const makeSelect = () => ({
    value: "heuristic",
    options: [],
    appendChild(option) { this.options.push(option); },
  });
  const trainingSelect = makeSelect();
  const demoSelect = makeSelect();
  const trainer = new context.TetrisRL.TrainingController([trainingSelect, demoSelect]);
  const config = {
    episodes: 2,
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
    epsilonDecayEpisodes: 2,
    targetClip: 10,
  };

  const record = trainer.create("Browser test agent", config);
  assert.strictEqual(trainingSelect.value, record.id);
  assert.strictEqual(demoSelect.value, record.id);
  assert.ok(demoSelect.options.some((option) => option.value === record.id));
  assert.strictEqual(record.modelData, null);

  await trainer.start(record.id, config);
  assert.strictEqual(trainer.status, "Ready");
  assert.strictEqual(trainer.episode, 2);
  assert.strictEqual(record.history.length, 2);
  assert.strictEqual(record.modelData.type, "feature-double-dqn");
  assert.ok(saved.has("tetris-rl-models-v1"));

  const firstOutputBias = record.modelData.model.b3[0];
  const revisedConfig = { ...config, learningRate: 0.0005 };
  trainer.saveConfig(record.id, revisedConfig);
  await trainer.start(record.id, revisedConfig);
  assert.strictEqual(record.history.length, 4);
  assert.strictEqual(record.config.learningRate, 0.0005);
  assert.notStrictEqual(record.modelData.model.b3[0], firstOutputBias);

  const reloadedDemoSelect = makeSelect();
  const reloaded = new context.TetrisRL.TrainingController(reloadedDemoSelect);
  assert.ok(reloaded.getRecord(record.id)?.modelData);
  assert.ok(reloadedDemoSelect.options.some((option) => option.value === record.id));

  const model = new context.TetrisRL.BrowserDqnModel(record.modelData);
  const prediction = model.predict(Array(22).fill(0));
  assert.ok(Number.isFinite(prediction));
  console.log("Browser model training test passed");
}

main().catch((error) => {
  console.error(error);
  process.exit(1);
});
