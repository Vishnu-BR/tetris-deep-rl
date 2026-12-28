"use strict";

(function defineModelTesting(global) {
  const PIECE_NAMES = ["I", "O", "T", "S", "Z", "J", "L"];

  class ModelTestController {
    constructor() {
      this.running = false;
      this.runToken = 0;
      this.status = "Idle";
      this.completed = 0;
      this.total = 0;
      this.avgScore = null;
      this.bestScore = null;
      this.avgLines = null;
      this.estimatedSecondsRemaining = null;
      this.lastResult = null;
    }

    async start(modelData, games, maxSteps, difficulty, onUpdate) {
      if (!modelData?.model) throw new Error("Select a trained model before testing.");
      const total = integerInRange(games, 1, 200, "Test games");
      const stepLimit = integerInRange(maxSteps, 10, 5000, "Max moves");
      const difficultyLevel = integerInRange(difficulty, 1, 5, "Difficulty");
      this.stop(null, false);
      const token = ++this.runToken;
      this.running = true;
      this.status = "Testing";
      this.completed = 0;
      this.total = total;
      this.avgScore = null;
      this.bestScore = null;
      this.avgLines = null;
      this.estimatedSecondsRemaining = null;
      this.lastResult = null;

      const workerCount = Math.min(total, resolveWorkerCount());
      const workers = createWorkerPool(workerCount);
      const activeCount = workers.length || 1;
      const results = [];
      const startedAt = Date.now();
      if (onUpdate) onUpdate();

      try {
        for (let game = 1; game <= total;) {
          if (!this.running || token !== this.runToken) return null;
          const batchSize = Math.min(activeCount, total - game + 1);
          const jobs = Array.from({ length: batchSize }, (_, index) => {
            const gameNumber = game + index;
            const payload = {
              mode: "evaluate",
              jobId: `test-${token}-${gameNumber}`,
              episode: gameNumber,
              maxSteps: stepLimit,
              epsilon: 0,
              onlineData: modelData.model,
              difficulty: difficultyLevel,
            };
            return workers.length
              ? runWorkerGame(workers[index], payload)
              : Promise.resolve(runLocalGame(global, payload));
          });
          const outcomes = await Promise.all(jobs);
          if (!this.running || token !== this.runToken) return null;
          results.push(...outcomes.map((outcome) => outcome.result));
          game += outcomes.length;
          this.completed = results.length;
          this.avgScore = round(average(results.map((result) => result.score)), 1);
          this.bestScore = Math.max(...results.map((result) => result.score));
          this.avgLines = round(average(results.map((result) => result.lines)), 1);
          const rate = results.length / Math.max(0.001, (Date.now() - startedAt) / 1000);
          this.estimatedSecondsRemaining = Math.max(0, Math.ceil((total - results.length) / rate));
          if (onUpdate) onUpdate();
          await new Promise((resolve) => setTimeout(resolve, 0));
        }
      } finally {
        for (const worker of workers) worker.terminate();
      }

      this.running = false;
      this.status = "Complete";
      this.estimatedSecondsRemaining = 0;
      this.lastResult = {
        games: total,
        maxSteps: stepLimit,
        difficulty: difficultyLevel,
        avgScore: this.avgScore,
        bestScore: this.bestScore,
        avgLines: this.avgLines,
        results,
      };
      if (onUpdate) onUpdate();
      return this.lastResult;
    }

    stop(onUpdate, markStopped = true) {
      this.runToken += 1;
      const wasRunning = this.running;
      this.running = false;
      this.estimatedSecondsRemaining = null;
      if (markStopped && wasRunning) this.status = "Stopped";
      if (onUpdate) onUpdate();
    }

    recommend(record) {
      if (!record?.modelData || !this.lastResult) {
        throw new Error("Run a completed test on a custom trained model first.");
      }
      const previous = record.config;
      const next = { ...previous };
      const lines = this.lastResult.avgLines;

      if (lines < 2) {
        next.episodes = clamp(Math.ceil(previous.episodes * 2), 50, 2000);
        next.epsilonEnd = Math.max(previous.epsilonEnd, 0.1);
        next.replaySize = clamp(Math.max(previous.replaySize, 10000), 100, 50000);
        next.minReplay = clamp(Math.max(previous.minReplay, 300), 1, next.replaySize);
      } else if (lines < 10) {
        next.episodes = clamp(Math.ceil(previous.episodes * 1.5), 50, 2000);
        next.epsilonEnd = clamp(previous.epsilonEnd * 0.9, 0.03, 0.1);
        next.batchSize = clamp(Math.max(previous.batchSize, 32), 1, 256);
      } else {
        next.episodes = clamp(Math.ceil(previous.episodes * 1.25), 50, 2000);
        next.epsilonEnd = clamp(previous.epsilonEnd * 0.75, 0.01, 0.05);
        next.batchSize = clamp(Math.max(previous.batchSize, 64), 1, 256);
      }

      const recentLosses = (record.history || [])
        .slice(-20)
        .map((item) => item.avgLoss)
        .filter(Number.isFinite);
      const recentLoss = recentLosses.length ? average(recentLosses) : 0;
      if (recentLoss > 2) next.learningRate = Math.max(0.00001, previous.learningRate * 0.5);
      else if (lines < 2) next.learningRate = Math.min(0.001, previous.learningRate * 1.15);

      next.epsilonDecayEpisodes = clamp(
        Math.max(previous.epsilonDecayEpisodes, Math.round(next.episodes * 0.8)),
        1,
        2000
      );
      next.parallelWorkers = 0;
      next.trainEvery = lines < 2 ? Math.min(previous.trainEvery, 4) : previous.trainEvery;

      const changed = Object.keys(next)
        .filter((key) => next[key] !== previous[key])
        .map((key) => ({
          key,
          label: PARAMETER_LABELS[key] || key,
          from: previous[key],
          to: next[key],
          reason: recommendationReason(key, lines, recentLoss),
        }));
      return {
        config: next,
        changes: changed,
        summary: changed.length
          ? `${changed.length} change${changed.length === 1 ? "" : "s"} recommended from ${this.lastResult.games} test game${this.lastResult.games === 1 ? "" : "s"}.`
          : "The current parameters already match the recommendation.",
      };
    }
  }

  const PARAMETER_LABELS = {
    episodes: "Training episodes",
    epsilonEnd: "Final exploration rate",
    replaySize: "Replay memory size",
    minReplay: "Minimum replay samples",
    batchSize: "Batch size",
    learningRate: "Learning rate",
    epsilonDecayEpisodes: "Exploration decay",
    parallelWorkers: "Parallel workers",
    trainEvery: "Training frequency",
  };

  function recommendationReason(key, lines, recentLoss) {
    const struggling = lines < 2;
    const improving = lines < 10;
    const reasons = {
      episodes: struggling
        ? "The model cleared very few lines, so it needs substantially more practice."
        : improving
          ? "The model is learning, but more episodes should make its play more consistent."
          : "The model is performing well; extra episodes can refine the policy further.",
      epsilonEnd: struggling
        ? "Keep more random exploration so the model can discover strategies beyond its current behavior."
        : "Use fewer random moves near the end so the model relies more on what it learned.",
      replaySize: "Store a wider variety of past moves so training is less repetitive.",
      minReplay: "Collect more experience before learning starts to avoid training on a tiny sample.",
      batchSize: "Larger batches make each update steadier now that the model has useful experience.",
      learningRate: recentLoss > 2
        ? "Recent training loss is high, so smaller learning steps should reduce unstable updates."
        : "The model is struggling with stable loss, so a slightly larger step may help it learn faster.",
      epsilonDecayEpisodes: "Spread exploration across most of the longer training run instead of ending it too early.",
      parallelWorkers: "Automatically use the available CPU cores to finish the recommended run faster.",
      trainEvery: "Learn more frequently because the test result shows the model is still struggling.",
    };
    return reasons[key] || "This value better matches the latest test result.";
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
      for (const worker of workers) worker.terminate();
      console.warn("Parallel model testing unavailable; using the main thread", error);
      return [];
    }
  }

  function resolveWorkerCount() {
    if (typeof global.Worker !== "function") return 1;
    const cores = Number(global.navigator?.hardwareConcurrency) || 4;
    return Math.max(2, Math.min(8, cores - 1));
  }

  function runWorkerGame(worker, payload) {
    return new Promise((resolve, reject) => {
      worker.onmessage = (event) => {
        if (event.data.jobId !== payload.jobId) return;
        if (event.data.error) reject(new Error(event.data.error));
        else resolve(event.data);
      };
      worker.onerror = (event) => reject(new Error(event.message || "A model test worker failed."));
      worker.postMessage(payload);
    });
  }

  function runLocalGame(runtime, payload) {
    const model = new runtime.TetrisRL.BrowserDqnModel({ model: payload.onlineData });
    const env = new runtime.TetrisRL.TetrisRLEnv();
    env.reset();
    env.game.setDifficulty(payload.difficulty, true);
    let steps = 0;
    for (; steps < payload.maxSteps && !env.isDone(); steps += 1) {
      const actions = env.getLegalActions();
      if (!actions.length) break;
      let best = actions[0];
      let bestQ = -Infinity;
      for (const action of actions) {
        const q = model.predict(actionInput(env, action));
        if (q > bestQ) {
          bestQ = q;
          best = action;
        }
      }
      env.step(best);
    }
    return {
      jobId: payload.jobId,
      result: {
        episode: payload.episode,
        score: env.game.score,
        lines: env.game.lines,
        steps,
        epsilon: 0,
      },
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

  function oneHot(name) {
    return PIECE_NAMES.map((piece) => (piece === name ? 1 : 0));
  }

  function integerInRange(value, min, max, label) {
    const number = Number(value);
    if (!Number.isInteger(number) || number < min || number > max) {
      throw new Error(`${label} must be a whole number from ${min} to ${max}.`);
    }
    return number;
  }

  function average(values) {
    return values.reduce((sum, value) => sum + value, 0) / Math.max(1, values.length);
  }

  function round(value, places) {
    const factor = 10 ** places;
    return Math.round(value * factor) / factor;
  }

  function clamp(value, min, max) {
    return Math.max(min, Math.min(max, value));
  }

  global.TetrisRL = {
    ...(global.TetrisRL || {}),
    ModelTestController,
  };
})(globalThis);
