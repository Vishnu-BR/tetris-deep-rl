"use strict";

(function runApp(global) {
  const { DIFFICULTIES, DqnAI, HeuristicAI, ModelTestController, Renderer, TetrisGame, TrainingController, recommendedTrainingWorkers, validateTrainingConfig } = global.TetrisRL;

  const PRESETS = {
    quick: {
      episodes: 10, maxSteps: 120, hiddenSize: 24, learningRate: 0.001, gamma: 0.95,
      batchSize: 8, replaySize: 800, minReplay: 40, targetUpdate: 50,
      epsilonStart: 1, epsilonEnd: 0.1, epsilonDecayEpisodes: 10, targetClip: 15,
      parallelWorkers: 0, trainEvery: 4,
    },
    balanced: {
      episodes: 80, maxSteps: 400, hiddenSize: 64, learningRate: 0.0003, gamma: 0.99,
      batchSize: 32, replaySize: 5000, minReplay: 150, targetUpdate: 250,
      epsilonStart: 1, epsilonEnd: 0.05, epsilonDecayEpisodes: 65, targetClip: 20,
      parallelWorkers: 0, trainEvery: 4,
    },
    deep: {
      episodes: 300, maxSteps: 700, hiddenSize: 128, learningRate: 0.00015, gamma: 0.995,
      batchSize: 64, replaySize: 20000, minReplay: 500, targetUpdate: 500,
      epsilonStart: 1, epsilonEnd: 0.02, epsilonDecayEpisodes: 240, targetClip: 30,
      parallelWorkers: 0, trainEvery: 4,
    },
  };

  const AI_SPEEDS = [1, 2, 5, 10, 25, 50];
  const AI_SPEED_LABELS = ["Realtime", "Quick", "Fast", "Rapid", "Turbo", "Max turbo"];
  const AI_ACTION_MS = 90;
  const MAX_AI_ACTIONS_PER_FRAME = 80;

  const CONFIG_FIELDS = {
    episodes: "episodesInput",
    maxSteps: "maxStepsInput",
    hiddenSize: "hiddenSizeInput",
    parallelWorkers: "parallelWorkersInput",
    learningRate: "learningRateInput",
    gamma: "gammaInput",
    batchSize: "batchSizeInput",
    replaySize: "replaySizeInput",
    minReplay: "minReplayInput",
    targetUpdate: "targetUpdateInput",
    trainEvery: "trainEveryInput",
    epsilonStart: "epsilonStartInput",
    epsilonEnd: "epsilonEndInput",
    epsilonDecayEpisodes: "epsilonDecayInput",
    targetClip: "targetClipInput",
  };

  const game = new TetrisGame();
  const renderer = new Renderer(game);
  const heuristicAi = new HeuristicAI(game);
  const dqnAi = new DqnAI(game);
  let running = false;
  let aiMode = false;
  let trainingMode = false;
  let testingMode = false;
  let selectedModel = "heuristic";
  let bundledModelData = null;
  let lastTime = 0;
  let dropCounter = 0;
  let aiCounter = 0;
  let aiSpeedMultiplier = 5;

  const scoreEl = document.getElementById("score");
  const linesEl = document.getElementById("lines");
  const levelEl = document.getElementById("level");
  const statusText = document.getElementById("statusText");
  const humanModeBtn = document.getElementById("humanModeBtn");
  const aiModeBtn = document.getElementById("aiModeBtn");
  const trainingModeBtn = document.getElementById("trainingModeBtn");
  const testingModeBtn = document.getElementById("testingModeBtn");
  const trainingPanel = document.getElementById("trainingPanel");
  const testingPanel = document.getElementById("testingPanel");
  const demoPanel = document.getElementById("demoPanel");
  const modelSelect = document.getElementById("modelSelect");
  const demoModelSelect = document.getElementById("demoModelSelect");
  const testModelSelect = document.getElementById("testModelSelect");
  const demoModelStatus = document.getElementById("demoModelStatus");
  const presetSelect = document.getElementById("trainingPreset");
  const parallelWorkersInput = document.getElementById("parallelWorkersInput");
  const parallelWorkersHint = document.getElementById("parallelWorkersHint");
  const configMessage = document.getElementById("configMessage");
  const trainBtn = document.getElementById("trainBtn");
  const stopTrainBtn = document.getElementById("stopTrainBtn");
  const trainStatusEl = document.getElementById("trainStatus");
  const trainEpisodeEl = document.getElementById("trainEpisode");
  const trainBestScoreEl = document.getElementById("trainBestScore");
  const trainAvgLinesEl = document.getElementById("trainAvgLines");
  const trainEpsilonEl = document.getElementById("trainEpsilon");
  const trainLossEl = document.getElementById("trainLoss");
  const trainWorkersEl = document.getElementById("trainWorkers");
  const trainSpeedEl = document.getElementById("trainSpeed");
  const trainEtaEl = document.getElementById("trainEta");
  const trainProgress = document.getElementById("trainProgress");
  const trainProgressLabel = document.getElementById("trainProgressLabel");
  const runTestBtn = document.getElementById("runTestBtn");
  const stopTestBtn = document.getElementById("stopTestBtn");
  const autoTuneBtn = document.getElementById("autoTuneBtn");
  const autoTuneReview = document.getElementById("autoTuneReview");
  const autoTuneReviewSummary = document.getElementById("autoTuneReviewSummary");
  const autoTuneChanges = document.getElementById("autoTuneChanges");
  const applyAutoTuneBtn = document.getElementById("applyAutoTuneBtn");
  const cancelAutoTuneBtn = document.getElementById("cancelAutoTuneBtn");
  const testMessage = document.getElementById("testMessage");
  const testProgress = document.getElementById("testProgress");
  const testProgressLabel = document.getElementById("testProgressLabel");
  const humanDifficulty = document.getElementById("humanDifficulty");
  const demoDifficulty = document.getElementById("demoDifficulty");
  const testDifficulty = document.getElementById("testDifficulty");
  const demoSpeed = document.getElementById("demoSpeed");
  const training = new TrainingController([modelSelect, demoModelSelect, testModelSelect]);
  const testing = new ModelTestController();
  let pendingAutoTune = null;

  function update(time = 0) {
    const delta = time - lastTime;
    lastTime = time;
    if (running && !game.paused && !game.gameOver) {
      dropCounter += delta * (aiMode ? aiSpeedMultiplier : 1);
      aiCounter += delta * aiSpeedMultiplier;
      if (aiMode) {
        let actions = 0;
        while (aiCounter >= AI_ACTION_MS && actions < MAX_AI_ACTIONS_PER_FRAME && !game.gameOver) {
          currentAi().update();
          aiCounter -= AI_ACTION_MS;
          actions += 1;
        }
        if (actions === MAX_AI_ACTIONS_PER_FRAME) aiCounter = Math.min(aiCounter, AI_ACTION_MS * 2);
      }
      if (dropCounter > game.dropMs) {
        game.tick();
        dropCounter = 0;
      }
    }
    draw();
    requestAnimationFrame(update);
  }

  function draw() {
    renderer.draw();
    scoreEl.textContent = String(game.score);
    linesEl.textContent = String(game.lines);
    levelEl.textContent = String(game.level);
    if (trainingMode) statusText.textContent = `Model lab - ${modelLabel(modelSelect.value)}`;
    else if (testingMode) statusText.textContent = `Test & tune - ${modelLabel(testModelSelect.value)}`;
    else if (aiMode) statusText.textContent = `AI demo mode - ${modelLabel(selectedModel)}`;
    else statusText.textContent = "Human mode";
  }

  function setMode(nextMode) {
    aiMode = nextMode === "ai";
    trainingMode = nextMode === "training";
    testingMode = nextMode === "testing";
    humanModeBtn.classList.toggle("active", nextMode === "human");
    aiModeBtn.classList.toggle("active", aiMode);
    trainingModeBtn.classList.toggle("active", trainingMode);
    testingModeBtn.classList.toggle("active", testingMode);
    trainingPanel.hidden = !trainingMode;
    testingPanel.hidden = !testingMode;
    demoPanel.hidden = nextMode !== "ai";
    document.getElementById("gameControls").hidden = nextMode !== "human";
    document.getElementById("humanDifficultyPanel").hidden = nextMode !== "human";
    document.getElementById("touchControls").hidden = nextMode !== "human";
    game.paused = trainingMode || testingMode || nextMode === "ai";
  }

  function modelLabel(id) {
    if (id === "double-dqn") return "Bundled Double DQN";
    const record = training.getRecord(id);
    return record ? record.name : "Heuristic Baseline";
  }

  function currentAi() {
    return selectedModel !== "heuristic" && dqnAi.model ? dqnAi : heuristicAi;
  }

  function activateModel(id) {
    if (id === "heuristic") return true;
    const modelData = modelDataFor(id);
    if (!modelData) {
      showMessage("This model has no trained weights yet. Train it before using it.", true);
      return false;
    }
    dqnAi.loadData(modelData);
    return true;
  }

  function modelDataFor(id) {
    return id === "double-dqn" ? bundledModelData : training.getModelData(id);
  }

  function collectConfig() {
    const config = {};
    for (const [key, id] of Object.entries(CONFIG_FIELDS)) {
      config[key] = Number(document.getElementById(id).value);
    }
    return config;
  }

  function applyConfig(config) {
    for (const [key, id] of Object.entries(CONFIG_FIELDS)) {
      if (config[key] !== undefined) document.getElementById(id).value = String(config[key]);
    }
    updateParallelWorkersHint();
  }

  function updateParallelWorkersHint() {
    const selected = Number(parallelWorkersInput.value);
    if (selected === 0) {
      const cores = Number(global.navigator?.hardwareConcurrency) || 4;
      const workers = recommendedTrainingWorkers();
      parallelWorkersHint.textContent = cores >= 8
        ? `Detected ${cores} CPU cores: Auto will run ${workers} games together. Game simulation and model updates alternate, so the M-series CPU can use every core without running both phases at once.`
        : `Detected ${cores} CPU cores: Auto will run ${workers} games together and reserve one core for model updates and the UI.`;
      return;
    }
    parallelWorkersHint.textContent = `${selected} games will run together. Manual values above the CPU core count may be slower and use more memory.`;
  }

  parallelWorkersInput.addEventListener("change", updateParallelWorkersHint);

  function showMessage(message, isError = false) {
    configMessage.textContent = message;
    configMessage.classList.toggle("error", isError);
  }

  function updateTrainingMetrics() {
    trainStatusEl.textContent = training.status;
    trainEpisodeEl.textContent = String(training.episode);
    trainBestScoreEl.textContent = String(training.bestScore);
    trainAvgLinesEl.textContent = String(training.avgLines);
    trainEpsilonEl.textContent = training.epsilon === null ? "—" : String(training.epsilon);
    trainLossEl.textContent = training.avgLoss === null ? "—" : String(training.avgLoss);
    trainWorkersEl.textContent = training.activeWorkers ? String(training.activeWorkers) : "—";
    trainSpeedEl.textContent = training.episodesPerSecond ? `${training.episodesPerSecond} ep/s` : "—";
    trainEtaEl.textContent = formatDuration(training.estimatedSecondsRemaining);
    const progress = training.totalEpisodes
      ? Math.min(100, Math.round((training.episode / training.totalEpisodes) * 100))
      : 0;
    trainProgress.value = progress;
    trainProgress.textContent = `${progress}%`;
    trainProgressLabel.textContent = `${progress}%`;
    trainBtn.disabled = training.running;
    stopTrainBtn.disabled = !training.running;
  }

  function formatDuration(seconds) {
    if (seconds === null || seconds === undefined || !Number.isFinite(seconds)) return "—";
    if (seconds <= 0) return "Done";
    if (seconds < 60) return `${seconds}s`;
    const minutes = Math.floor(seconds / 60);
    const remainder = seconds % 60;
    return `${minutes}m ${remainder}s`;
  }

  function updateDifficultyLabel(input, outputId) {
    const level = Number(input.value);
    const definition = DIFFICULTIES[level] || DIFFICULTIES[3];
    document.getElementById(outputId).textContent = `${level} · ${definition.label}`;
  }

  humanDifficulty.addEventListener("input", () => updateDifficultyLabel(humanDifficulty, "humanDifficultyValue"));
  humanDifficulty.addEventListener("change", () => {
    game.setDifficulty(Number(humanDifficulty.value), true);
    running = false;
    draw();
  });
  demoDifficulty.addEventListener("input", () => updateDifficultyLabel(demoDifficulty, "demoDifficultyValue"));
  testDifficulty.addEventListener("input", () => updateDifficultyLabel(testDifficulty, "testDifficultyValue"));

  function updateAiSpeed() {
    const index = Math.max(0, Math.min(AI_SPEEDS.length - 1, Number(demoSpeed.value) || 0));
    aiSpeedMultiplier = AI_SPEEDS[index];
    document.getElementById("demoSpeedValue").textContent = `${aiSpeedMultiplier}× · ${AI_SPEED_LABELS[index]}`;
  }

  demoSpeed.addEventListener("input", updateAiSpeed);

  document.getElementById("startBtn").addEventListener("click", () => {
    if (aiMode) {
      document.getElementById("startDemoBtn").click();
      return;
    }
    running = true;
    game.paused = false;
  });

  document.getElementById("pauseBtn").addEventListener("click", () => {
    if (!game.gameOver) game.paused = !game.paused;
  });

  document.getElementById("restartBtn").addEventListener("click", () => {
    game.setDifficulty(Number(humanDifficulty.value), true);
    heuristicAi.plan = [];
    dqnAi.plan = [];
    running = true;
  });

  humanModeBtn.addEventListener("click", () => setMode("human"));
  aiModeBtn.addEventListener("click", () => {
    setMode("ai");
    running = false;
    document.getElementById("startDemoBtn").disabled = false;
    document.getElementById("stopDemoBtn").disabled = true;
    updateDemoStatus();
  });
  trainingModeBtn.addEventListener("click", () => setMode("training"));
  testingModeBtn.addEventListener("click", () => {
    setMode("testing");
    running = false;
    updateTestingMetrics();
  });

  presetSelect.addEventListener("change", () => {
    applyConfig(PRESETS[presetSelect.value] || PRESETS.balanced);
    showMessage(`${presetSelect.options?.[presetSelect.selectedIndex]?.textContent || "Preset"} settings applied. Create a model when ready.`);
  });

  modelSelect.addEventListener("change", () => {
    const record = training.getRecord(modelSelect.value);
    if (record) {
      applyConfig(record.config);
      showMessage(record.modelData ? `${record.name} is trained and ready to use.` : `${record.name} is ready to train.`);
    } else {
      showMessage(modelSelect.value === "heuristic" ? "The heuristic baseline has no trainable weights." : "Bundled trained model selected.");
    }
  });

  demoModelSelect.addEventListener("change", updateDemoStatus);
  testModelSelect.addEventListener("change", () => {
    clearAutoTuneReview();
    testing.lastResult = null;
    updateTestingMetrics();
    const record = training.getRecord(testModelSelect.value);
    setTestMessage(record?.modelData || testModelSelect.value === "double-dqn"
      ? "Ready to run isolated evaluation games."
      : "Train this model before testing it.");
  });

  function updateDemoStatus() {
    const id = demoModelSelect.value;
    const record = training.getRecord(id);
    if (record) {
      demoModelStatus.textContent = record.modelData
        ? `${record.name} is trained (${record.history.length} total episodes) and ready.`
        : `${record.name} has not been trained yet.`;
    } else if (id === "double-dqn") {
      demoModelStatus.textContent = bundledModelData ? "Bundled Double DQN is ready." : "Bundled model is still loading.";
    } else {
      demoModelStatus.textContent = "Heuristic baseline is ready—no training required.";
    }
  }

  document.getElementById("createModelBtn").addEventListener("click", () => {
    try {
      const record = training.create(document.getElementById("modelName").value, collectConfig());
      updateTrainingMetrics();
      updateDemoStatus();
      showMessage(`${record.name} created and saved. Adjust its parameters, save them, then train it.`);
    } catch (error) {
      showMessage(error.message, true);
    }
  });

  document.getElementById("saveConfigBtn").addEventListener("click", () => {
    try {
      const record = training.saveConfig(modelSelect.value, collectConfig());
      updateTrainingMetrics();
      showMessage(`${record.name}'s parameters were saved. You can train or retrain it now.`);
    } catch (error) {
      showMessage(error.message, true);
    }
  });

  trainBtn.addEventListener("click", async () => {
    try {
      const trainingId = modelSelect.value;
      const existing = training.getRecord(trainingId);
      showMessage(existing?.modelData
        ? `Retraining ${existing.name} from its saved weights with parallel episodes. Stop takes effect after the current worker batch.`
        : "Parallel training is running locally. Stop takes effect after the current worker batch.");
      await training.start(trainingId, collectConfig(), updateTrainingMetrics, (record) => {
        dqnAi.loadData(record.modelData);
        updateDemoStatus();
        showMessage(`${record.name} finished training and was saved in this browser.`);
      });
    } catch (error) {
      training.stop(updateTrainingMetrics, false);
      training.status = "Error";
      updateTrainingMetrics();
      showMessage(error.message, true);
    }
  });

  stopTrainBtn.addEventListener("click", () => {
    training.stop(updateTrainingMetrics);
    showMessage("Training stopped. Completed episodes from this unfinished run were not saved.");
  });

  document.getElementById("useModelBtn").addEventListener("click", () => {
    const record = training.getRecord(modelSelect.value);
    if (!record?.modelData) {
      showMessage("Train this model before sending it to AI Demo.", true);
      return;
    }
    demoModelSelect.value = modelSelect.value;
    setMode("ai");
    running = false;
    updateDemoStatus();
  });

  document.getElementById("startDemoBtn").addEventListener("click", () => {
    const id = demoModelSelect.value;
    if (!activateModel(id)) {
      updateDemoStatus();
      return;
    }
    selectedModel = id;
    game.setDifficulty(Number(demoDifficulty.value), true);
    aiCounter = 0;
    dropCounter = 0;
    heuristicAi.plan = [];
    dqnAi.plan = [];
    running = true;
    game.paused = false;
    document.getElementById("startDemoBtn").disabled = true;
    document.getElementById("stopDemoBtn").disabled = false;
    demoModelStatus.textContent = `${modelLabel(id)} is playing now.`;
    draw();
  });

  document.getElementById("stopDemoBtn").addEventListener("click", () => {
    running = false;
    game.paused = true;
    document.getElementById("startDemoBtn").disabled = false;
    document.getElementById("stopDemoBtn").disabled = true;
    demoModelStatus.textContent = `${modelLabel(selectedModel)} stopped at score ${game.score}.`;
    draw();
  });

  function setTestMessage(message, isError = false) {
    testMessage.textContent = message;
    testMessage.classList.toggle("error", isError);
  }

  function formatParameterValue(value) {
    if (typeof value !== "number") return String(value);
    if (value === 0) return "Auto";
    return String(Number(value.toPrecision(6)));
  }

  function clearAutoTuneReview() {
    pendingAutoTune = null;
    autoTuneReview.hidden = true;
    autoTuneChanges.textContent = "";
  }

  function showAutoTuneReview(sourceId, recommendation, isBundled) {
    pendingAutoTune = { sourceId, recommendation, isBundled };
    autoTuneReviewSummary.textContent = recommendation.changes.length
      ? `${recommendation.summary} Nothing changes until you press Apply.`
      : recommendation.summary;
    autoTuneChanges.innerHTML = recommendation.changes.map((change) => `
      <article class="auto-tune-change">
        <div class="auto-tune-change-values">
          <strong>${change.label}</strong>
          <span><del>${formatParameterValue(change.from)}</del><b aria-label="changes to">to</b><ins>${formatParameterValue(change.to)}</ins></span>
        </div>
        <p><span>Why</span>${change.reason}</p>
      </article>
    `).join("");
    applyAutoTuneBtn.disabled = recommendation.changes.length === 0;
    autoTuneReview.hidden = false;
    setTestMessage(isBundled
      ? "Reviewing a tunable copy of the bundled model. The copy will only be created when you apply the changes."
      : "Review the proposed values and reasons below, then apply or cancel them.");
  }

  function updateTestingMetrics() {
    const total = testing.total || Number(document.getElementById("testGamesInput").value) || 0;
    document.getElementById("testStatus").textContent = testing.status;
    document.getElementById("testGames").textContent = `${testing.completed} / ${total}`;
    document.getElementById("testAvgScore").textContent = testing.avgScore === null ? "—" : String(testing.avgScore);
    document.getElementById("testBestScore").textContent = testing.bestScore === null ? "—" : String(testing.bestScore);
    document.getElementById("testAvgLines").textContent = testing.avgLines === null ? "—" : String(testing.avgLines);
    document.getElementById("testEta").textContent = formatDuration(testing.estimatedSecondsRemaining);
    const progress = total ? Math.min(100, Math.round((testing.completed / total) * 100)) : 0;
    testProgress.value = progress;
    testProgress.textContent = `${progress}%`;
    testProgressLabel.textContent = `${progress}%`;
    runTestBtn.disabled = testing.running;
    stopTestBtn.disabled = !testing.running;
    autoTuneBtn.disabled = testing.running || !testing.lastResult || !modelDataFor(testModelSelect.value);
  }

  runTestBtn.addEventListener("click", async () => {
    try {
      clearAutoTuneReview();
      const modelData = modelDataFor(testModelSelect.value);
      setTestMessage("Running parallel evaluation games. The model weights are not changed during testing.");
      await testing.start(
        modelData,
        Number(document.getElementById("testGamesInput").value),
        Number(document.getElementById("testMaxStepsInput").value),
        Number(testDifficulty.value),
        updateTestingMetrics
      );
      if (testing.lastResult) {
        const difficultyName = DIFFICULTIES[testing.lastResult.difficulty]?.label || "Normal";
        setTestMessage(`Test complete at ${difficultyName}: ${testing.lastResult.games} games, ${testing.lastResult.avgLines} average lines. Review the result or auto-adjust the next training run.`);
      }
    } catch (error) {
      testing.stop(updateTestingMetrics, false);
      testing.status = "Error";
      updateTestingMetrics();
      setTestMessage(error.message, true);
    }
  });

  stopTestBtn.addEventListener("click", () => {
    testing.stop(updateTestingMetrics);
    setTestMessage("Model test stopped after the current worker batch.");
  });

  autoTuneBtn.addEventListener("click", () => {
    try {
      const sourceId = testModelSelect.value;
      const bundledConfig = sourceId === "double-dqn"
        ? validateTrainingConfig(bundledModelData.config)
        : null;
      if (bundledConfig && !bundledConfig.ok) throw new Error(bundledConfig.message);
      const record = training.getRecord(sourceId) || (sourceId === "double-dqn" ? {
        config: bundledConfig.config,
        history: bundledModelData.history || [],
        modelData: bundledModelData,
      } : null);
      const recommendation = testing.recommend(record);
      showAutoTuneReview(sourceId, recommendation, sourceId === "double-dqn");
    } catch (error) {
      setTestMessage(error.message, true);
    }
  });

  applyAutoTuneBtn.addEventListener("click", () => {
    try {
      if (!pendingAutoTune) throw new Error("Generate an auto-adjustment recommendation first.");
      const { sourceId, recommendation, isBundled } = pendingAutoTune;
      const record = isBundled
        ? training.createFromModel("Bundled Double DQN Tuned", bundledModelData)
        : training.getRecord(sourceId);
      if (!record) throw new Error("The selected model is no longer available.");
      training.saveConfig(record.id, recommendation.config);
      modelSelect.value = record.id;
      testModelSelect.value = record.id;
      applyConfig(recommendation.config);
      updateTrainingMetrics();
      clearAutoTuneReview();
      setTestMessage(`${isBundled ? `Created saved model ${record.name}. ` : ""}${recommendation.summary} The new values are saved. Open Training and retrain the model to use them.`);
    } catch (error) {
      setTestMessage(error.message, true);
    }
  });

  cancelAutoTuneBtn.addEventListener("click", () => {
    clearAutoTuneReview();
    setTestMessage("Auto-adjustment cancelled. No parameters were changed.");
  });

  document.getElementById("exportModelBtn").addEventListener("click", () => {
    const record = training.getRecord(modelSelect.value);
    if (!record?.modelData) {
      showMessage("Train a custom model before exporting it.", true);
      return;
    }
    if (typeof Blob === "undefined" || !global.URL?.createObjectURL) {
      showMessage("Model export is unavailable in this browser.", true);
      return;
    }
    const blob = new Blob([JSON.stringify(record.modelData, null, 2)], { type: "application/json" });
    const link = document.createElement("a");
    link.href = URL.createObjectURL(blob);
    link.download = `${record.name.replace(/[^a-z0-9]+/gi, "-").toLowerCase() || "tetris-model"}.json`;
    link.click();
    URL.revokeObjectURL(link.href);
    showMessage(`${record.name} exported as JSON.`);
  });

  document.getElementById("deleteModelBtn").addEventListener("click", () => {
    try {
      const name = modelLabel(modelSelect.value);
      training.delete(modelSelect.value);
      selectedModel = "heuristic";
      updateTrainingMetrics();
      showMessage(`${name} deleted from browser storage.`);
      updateDemoStatus();
    } catch (error) {
      showMessage(error.message, true);
    }
  });

  async function loadDqnModel() {
    const options = [modelSelect, demoModelSelect, testModelSelect]
      .map((select) => [...select.options].find((item) => item.value === "double-dqn"))
      .filter(Boolean);
    if (!options.length) return;
    try {
      for (const option of options) option.textContent = "Bundled Double DQN - loading";
      const response = await fetch("models/dqn_model.json", { cache: "no-store" });
      if (!response.ok) throw new Error("Model request failed");
      bundledModelData = await response.json();
      for (const option of options) {
        option.disabled = false;
        option.textContent = "Bundled Double DQN - trained";
      }
      if (selectedModel === "double-dqn") dqnAi.loadData(bundledModelData);
      updateDemoStatus();
      updateTestingMetrics();
    } catch (error) {
      for (const option of options) {
        option.disabled = true;
        option.textContent = "Bundled Double DQN - unavailable";
      }
      console.warn("Unable to load DQN model", error);
    }
  }

  document.addEventListener("keydown", (event) => {
    if (aiMode && !["KeyP", "Escape", "KeyR"].includes(event.code)) return;
    if (event.code === "ArrowLeft" || event.code === "KeyA") game.move(-1);
    else if (event.code === "ArrowRight" || event.code === "KeyD") game.move(1);
    else if (event.code === "ArrowUp" || event.code === "KeyW") game.rotate();
    else if (event.code === "ArrowDown" || event.code === "KeyS") game.softDrop();
    else if (event.code === "Space") game.hardDrop();
    else if (event.code === "KeyP" || event.code === "Escape") game.paused = !game.paused;
    else if (event.code === "KeyR") game.reset();
  });

  document.querySelectorAll("[data-action]").forEach((button) => {
    button.addEventListener("click", () => {
      if (aiMode) return;
      const action = button.dataset.action;
      if (action === "left") game.move(-1);
      else if (action === "right") game.move(1);
      else if (action === "rotate") game.rotate();
      else if (action === "down") game.softDrop();
      else if (action === "drop") game.hardDrop();
    });
  });

  global.TetrisRL.app = {
    draw,
    game,
    training,
    testing,
    get aiSpeedMultiplier() { return aiSpeedMultiplier; },
    get aiMode() { return aiMode; },
    get running() { return running; },
    setMode,
  };

  applyConfig(PRESETS.balanced);
  updateDifficultyLabel(humanDifficulty, "humanDifficultyValue");
  updateDifficultyLabel(demoDifficulty, "demoDifficultyValue");
  updateDifficultyLabel(testDifficulty, "testDifficultyValue");
  updateAiSpeed();
  updateTrainingMetrics();
  updateDemoStatus();
  updateTestingMetrics();
  draw();
  loadDqnModel();
  requestAnimationFrame(update);
})(globalThis);
