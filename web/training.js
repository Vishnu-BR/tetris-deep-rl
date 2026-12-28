"use strict";

(function defineTraining(global) {
  const PIECE_NAMES = ["I", "O", "T", "S", "Z", "J", "L"];
  const STORAGE_KEY = "tetris-rl-models-v1";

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
      const count = Math.min(size, this.items.length);
      for (let index = 0; index < count; index += 1) {
        batch.push(this.items[Math.floor(Math.random() * this.items.length)]);
      }
      return batch;
    }

    get length() {
      return this.items.length;
    }
  }

  class TrainableMLP {
    constructor(inputSize, hiddenSize) {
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
      const copy = new TrainableMLP(this.inputSize, this.hiddenSize);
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

    train(input, target, learningRate) {
      const cache = this.forward(input);
      const error = cache.output - target;
      const gradOutput = Math.max(-10, Math.min(10, error));
      const previousW3 = this.w3[0].slice();
      const previousW2 = this.w2.map((row) => row.slice());

      for (let col = 0; col < this.hiddenSize; col += 1) {
        this.w3[0][col] -= learningRate * gradOutput * cache.a2[col];
      }
      this.b3[0] -= learningRate * gradOutput;

      const gradA2 = previousW3.map((weight) => gradOutput * weight);
      const gradZ2 = gradA2.map((value, index) => value * reluGrad(cache.z2[index]));
      for (let row = 0; row < this.hiddenSize; row += 1) {
        for (let col = 0; col < this.hiddenSize; col += 1) {
          this.w2[row][col] -= learningRate * gradZ2[row] * cache.a1[col];
        }
        this.b2[row] -= learningRate * gradZ2[row];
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
          this.w1[row][col] -= learningRate * gradZ1[row] * cache.input[col];
        }
        this.b1[row] -= learningRate * gradZ1[row];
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

  class TrainingController {
    constructor(modelSelects) {
      this.modelSelects = (Array.isArray(modelSelects) ? modelSelects : [modelSelects]).filter(Boolean);
      this.models = readStoredModels();
      this.running = false;
      this.runToken = 0;
      this.episode = 0;
      this.bestScore = 0;
      this.avgLines = 0;
      this.epsilon = null;
      this.avgLoss = null;
      this.activeWorkers = 0;
      this.episodesPerSecond = 0;
      this.totalEpisodes = 0;
      this.estimatedSecondsRemaining = null;
      this.status = "Idle";
      this.populateOptions();
    }

    populateOptions() {
      for (const record of this.models) this.addOption(record);
    }

    addOption(record) {
      for (const select of this.modelSelects) {
        if (!select.options) continue;
        const existing = [...select.options].find((option) => option.value === record.id);
        if (existing) {
          existing.textContent = modelOptionLabel(record);
          existing.disabled = false;
          continue;
        }
        if (typeof document === "undefined" || typeof document.createElement !== "function") continue;
        const option = document.createElement("option");
        option.value = record.id;
        option.textContent = modelOptionLabel(record);
        select.appendChild(option);
      }
    }

    create(name, config) {
      const validation = validateConfig(config);
      if (!validation.ok) throw new Error(validation.message);
      const cleanName = String(name || "").trim();
      if (!cleanName) throw new Error("Give the new model a name.");

      const record = {
        id: `custom-${Date.now()}-${Math.random().toString(36).slice(2, 7)}`,
        name: cleanName.slice(0, 40),
        createdAt: new Date().toISOString(),
        config: validation.config,
        history: [],
        modelData: null,
      };
      this.models.push(record);
      try {
        this.persist();
      } catch (error) {
        this.models.pop();
        throw error;
      }
      this.addOption(record);
      for (const select of this.modelSelects) select.value = record.id;
      this.status = "Model created";
      this.resetMetrics();
      return record;
    }

    createFromModel(name, modelData) {
      if (!modelData?.model || !modelData?.config) throw new Error("The source model is invalid.");
      const validation = validateConfig(modelData.config);
      if (!validation.ok) throw new Error(validation.message);
      const baseName = String(name || "Tuned Model").trim().slice(0, 40) || "Tuned Model";
      const existingNames = new Set(this.models.map((model) => model.name));
      let uniqueName = baseName;
      let suffix = 2;
      while (existingNames.has(uniqueName)) {
        uniqueName = `${baseName.slice(0, 35)} ${suffix}`;
        suffix += 1;
      }
      const copiedModelData = JSON.parse(JSON.stringify(modelData));
      const record = {
        id: `custom-${Date.now()}-${Math.random().toString(36).slice(2, 7)}`,
        name: uniqueName,
        createdAt: new Date().toISOString(),
        trainedAt: copiedModelData.createdAt || new Date().toISOString(),
        config: validation.config,
        history: Array.isArray(copiedModelData.history) ? copiedModelData.history : [],
        modelData: copiedModelData,
      };
      record.modelData.name = uniqueName;
      this.models.push(record);
      try {
        this.persist();
      } catch (error) {
        this.models.pop();
        throw error;
      }
      this.addOption(record);
      for (const select of this.modelSelects) select.value = record.id;
      this.status = "Model copied";
      return record;
    }

    saveConfig(id, config) {
      const record = this.getRecord(id);
      if (!record) throw new Error("Select a custom model before saving parameters.");
      const validation = validateConfig(config);
      if (!validation.ok) throw new Error(validation.message);
      record.config = validation.config;
      this.persist();
      this.status = "Parameters saved";
      return record;
    }

    getRecord(id) {
      return this.models.find((model) => model.id === id) || null;
    }

    getModelData(id) {
      return this.getRecord(id)?.modelData || null;
    }

    async start(id, config, onUpdate, onComplete) {
      const record = this.getRecord(id);
      if (!record) throw new Error("Create and select a custom model before training.");
      const validation = validateConfig(config || record.config);
      if (!validation.ok) throw new Error(validation.message);
      if (!global.TetrisRL.TetrisRLEnv) throw new Error("The browser RL environment is unavailable.");

      this.stop(null, false);
      const token = ++this.runToken;
      const trainingConfig = validation.config;
      record.config = trainingConfig;
      this.persist();
      this.running = true;
      const requestedWorkers = Math.min(
        trainingConfig.episodes,
        resolveWorkerCount(trainingConfig.parallelWorkers)
      );
      const workers = createWorkerPool(requestedWorkers);
      this.activeWorkers = workers.length || 1;
      this.status = workers.length > 1 ? `Training · ${workers.length} parallel` : "Training";
      this.resetMetrics();
      this.activeWorkers = workers.length || 1;
      this.totalEpisodes = trainingConfig.episodes;
      if (onUpdate) onUpdate();

      const online = new TrainableMLP(22, trainingConfig.hiddenSize);
      const canContinue = record.modelData?.model?.hiddenSize === trainingConfig.hiddenSize;
      if (canContinue) online.load(record.modelData.model);
      const target = online.clone();
      const bestModel = online.clone();
      const replay = new ReplayBuffer(trainingConfig.replaySize);
      const history = [];
      let globalStep = 0;
      let bestScore = -Infinity;
      const startedAt = Date.now();

      try {
        for (let episode = 1; episode <= trainingConfig.episodes;) {
          if (!this.running || token !== this.runToken) return null;
          const batchSize = Math.min(this.activeWorkers, trainingConfig.episodes - episode + 1);
          const onlineData = online.toJSON();
          const targetData = target.toJSON();
          const jobs = Array.from({ length: batchSize }, (_, index) => {
            const episodeNumber = episode + index;
            const epsilon = episodeEpsilon(episodeNumber, trainingConfig);
            const payload = {
              jobId: `${token}-${episodeNumber}`,
              episode: episodeNumber,
              maxSteps: trainingConfig.maxSteps,
              epsilon,
              onlineData,
              targetData,
            };
            return workers.length
              ? runWorkerEpisode(workers[index], payload)
              : Promise.resolve(runLocalEpisode(global, payload));
          });
          const outcomes = await Promise.all(jobs);
          if (!this.running || token !== this.runToken) return null;

          for (const outcome of outcomes) {
            let lossSum = 0;
            let lossCount = 0;
            for (const experience of outcome.experiences) {
              replay.push(experience);
              globalStep += 1;
              if (replay.length >= trainingConfig.minReplay && globalStep % trainingConfig.trainEvery === 0) {
                for (const sample of replay.sample(trainingConfig.batchSize)) {
                  const targetValue = sample.reward + (sample.done ? 0 : trainingConfig.gamma * sample.nextQ);
                  const clipped = Math.max(-trainingConfig.targetClip, Math.min(trainingConfig.targetClip, targetValue));
                  lossSum += online.train(sample.input, clipped, trainingConfig.learningRate);
                  lossCount += 1;
                }
              }
              if (globalStep % trainingConfig.targetUpdate === 0) target.copyFrom(online);
            }

            const result = { ...outcome.result, avgLoss: lossCount ? round(lossSum / lossCount, 5) : 0 };
            history.push(result);
            if (result.score > bestScore) {
              bestScore = result.score;
              bestModel.copyFrom(online);
            }
            this.bestScore = Math.max(this.bestScore, result.score);
            this.epsilon = result.epsilon;
            this.avgLoss = result.avgLoss;
          }

          episode += outcomes.length;
          this.episode = history.length;
          this.avgLines = round(history.reduce((sum, item) => sum + item.lines, 0) / history.length, 1);
          this.episodesPerSecond = round(history.length / Math.max(0.001, (Date.now() - startedAt) / 1000), 1);
          this.estimatedSecondsRemaining = this.episodesPerSecond
            ? Math.max(0, Math.ceil((trainingConfig.episodes - history.length) / this.episodesPerSecond))
            : null;
          if (onUpdate) onUpdate();
          await yieldToBrowser();
        }
      } finally {
        for (const worker of workers) worker.terminate();
      }

      record.history = [...(record.history || []), ...history];
      record.trainedAt = new Date().toISOString();
      record.modelData = makeModelData(record, bestModel);
      this.running = false;
      this.status = "Ready";
      this.activeWorkers = 0;
      this.estimatedSecondsRemaining = 0;
      this.persist();
      this.addOption(record);
      if (onUpdate) onUpdate();
      if (onComplete) onComplete(record);
      return record;
    }

    stop(onUpdate, markStopped = true) {
      this.runToken += 1;
      const wasRunning = this.running;
      this.running = false;
      this.activeWorkers = 0;
      this.estimatedSecondsRemaining = null;
      if (markStopped && wasRunning) this.status = "Stopped";
      if (onUpdate) onUpdate();
    }

    delete(id) {
      if (this.running) throw new Error("Stop training before deleting a model.");
      const index = this.models.findIndex((model) => model.id === id);
      if (index < 0) throw new Error("Only custom models can be deleted.");
      this.models.splice(index, 1);
      for (const select of this.modelSelects) {
        if (!select.options) continue;
        const option = [...select.options].find((item) => item.value === id);
        if (option && typeof option.remove === "function") option.remove();
        select.value = "heuristic";
      }
      this.persist();
      this.status = "Deleted";
    }

    persist() {
      try {
        if (!global.localStorage) throw new Error("Browser storage is unavailable.");
        global.localStorage.setItem(STORAGE_KEY, JSON.stringify(this.models));
      } catch (error) {
        console.warn("Unable to save models in browser storage", error);
        throw new Error("The model could not be saved in browser storage. Free some site storage and try again.");
      }
    }

    resetMetrics() {
      this.episode = 0;
      this.bestScore = 0;
      this.avgLines = 0;
      this.epsilon = null;
      this.avgLoss = null;
      this.activeWorkers = 0;
      this.episodesPerSecond = 0;
      this.totalEpisodes = 0;
      this.estimatedSecondsRemaining = null;
    }
  }

  function validateConfig(input) {
    const source = { parallelWorkers: 0, trainEvery: 4, ...(input || {}) };
    const ranges = {
      episodes: [1, 2000, true],
      maxSteps: [10, 2000, true],
      hiddenSize: [8, 256, true],
      learningRate: [0.00001, 0.1, false],
      gamma: [0, 1, false],
      batchSize: [1, 256, true],
      replaySize: [100, 50000, true],
      minReplay: [1, 10000, true],
      targetUpdate: [1, 5000, true],
      parallelWorkers: [0, 32, true],
      trainEvery: [1, 32, true],
      epsilonStart: [0, 1, false],
      epsilonEnd: [0, 1, false],
      epsilonDecayEpisodes: [1, 2000, true],
      targetClip: [1, 100, false],
    };
    const config = {};
    for (const [key, [min, max, integer]] of Object.entries(ranges)) {
      const value = Number(source[key]);
      if (!Number.isFinite(value) || value < min || value > max || (integer && !Number.isInteger(value))) {
        return { ok: false, message: `${key} must be ${integer ? "a whole number" : "a number"} from ${min} to ${max}.` };
      }
      config[key] = value;
    }
    if (config.epsilonEnd > config.epsilonStart) {
      return { ok: false, message: "Exploration end cannot be higher than exploration start." };
    }
    if (config.minReplay > config.replaySize) {
      return { ok: false, message: "Warm-up samples cannot exceed replay capacity." };
    }
    return { ok: true, config };
  }

  function makeModelData(record, model) {
    return {
      type: "feature-double-dqn",
      name: record.name,
      createdAt: record.trainedAt,
      config: record.config,
      history: record.history,
      model: model.toJSON(),
      inputDescription: [
        "linesCleared/4", "holes/50", "aggregateHeight/200", "maxHeight/20",
        "bumpiness/80", "rotation/4", "col/9", "level/20",
        "currentPiece one-hot I,O,T,S,Z,J,L", "nextPiece one-hot I,O,T,S,Z,J,L",
      ],
    };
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

  function episodeEpsilon(episode, config) {
    return Math.max(
      config.epsilonEnd,
      config.epsilonStart
        - (episode / config.epsilonDecayEpisodes) * (config.epsilonStart - config.epsilonEnd)
    );
  }

  function resolveWorkerCount(requested) {
    if (typeof global.Worker !== "function") return 1;
    if (requested > 0) return Math.min(32, requested);
    const cores = Number(global.navigator?.hardwareConcurrency) || 4;
    if (cores <= 2) return 1;
    const autoWorkers = cores >= 8 ? cores : cores - 1;
    return Math.max(2, Math.min(30, autoWorkers));
  }

  function createWorkerPool(count) {
    if (typeof global.Worker !== "function" || count <= 1) return [];
    const workers = [];
    try {
      for (let index = 0; index < count; index += 1) {
        workers.push(new global.Worker("training_worker.js?v=7"));
      }
      return workers;
    } catch (error) {
      if (workers.length) {
        console.warn(`Requested ${count} workers but the browser created ${workers.length}; continuing with the available workers.`, error);
        return workers;
      }
      console.warn("Parallel workers unavailable; using the main thread", error);
      return [];
    }
  }

  function runWorkerEpisode(worker, payload) {
    return new Promise((resolve, reject) => {
      worker.onmessage = (event) => {
        if (event.data.jobId !== payload.jobId) return;
        if (event.data.error) reject(new Error(event.data.error));
        else resolve(event.data);
      };
      worker.onerror = (event) => reject(new Error(event.message || "A training worker failed."));
      worker.postMessage(payload);
    });
  }

  function runLocalEpisode(runtime, payload) {
    const online = new TrainableMLP(payload.onlineData.inputSize, payload.onlineData.hiddenSize);
    online.load(payload.onlineData);
    const target = new TrainableMLP(payload.targetData.inputSize, payload.targetData.hiddenSize);
    target.load(payload.targetData);
    const env = new runtime.TetrisRL.TetrisRLEnv();
    env.reset();
    const experiences = [];
    let steps = 0;
    for (; steps < payload.maxSteps && !env.isDone(); steps += 1) {
      const action = chooseAction(env, online, payload.epsilon);
      if (!action) break;
      const input = actionInput(env, action);
      const result = env.step(action);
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
    return {
      jobId: payload.jobId,
      experiences,
      result: {
        episode: payload.episode,
        score: env.game.score,
        lines: env.game.lines,
        steps,
        epsilon: round(payload.epsilon, 3),
      },
    };
  }

  function readStoredModels() {
    try {
      const value = global.localStorage?.getItem(STORAGE_KEY);
      const records = value ? JSON.parse(value) : [];
      return Array.isArray(records) ? records : [];
    } catch (error) {
      console.warn("Unable to load saved browser models", error);
      return [];
    }
  }

  function modelOptionLabel(record) {
    return `${record.name} - ${record.modelData ? "trained" : "untrained"}`;
  }

  function yieldToBrowser() {
    return new Promise((resolve) => setTimeout(resolve, 0));
  }

  function oneHot(name) {
    return PIECE_NAMES.map((piece) => (piece === name ? 1 : 0));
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
    for (let index = 0; index < a.length; index += 1) total += a[index] * b[index];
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

  function round(value, places) {
    const factor = 10 ** places;
    return Math.round(value * factor) / factor;
  }

  global.TetrisRL = {
    ...(global.TetrisRL || {}),
    TrainingController,
    TrainableMLP,
    recommendedTrainingWorkers: () => resolveWorkerCount(0),
    validateTrainingConfig: validateConfig,
  };
})(globalThis);
