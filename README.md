# Tetris RL

**Status — Core features complete**

The playable demo, browser training and model evaluation are working. The latest 25-game run recorded a higher average score for Double DQN, while the heuristic player survived more games. The [project roadmap](TETRIS_RL_PROJECT_STRATEGY.txt) calls for repeated evaluations and further model improvements.

How does a learned player stack pieces compared with a player that scores each possible placement using fixed rules? This demo lets you watch both agents, train a new model in the browser, and test it against the heuristic baseline.

## Run the demo

From the repository root, start a local server with Python 3.

```bash
python3 -m http.server 8000 --bind 127.0.0.1 --directory web
```

Open [the demo](http://127.0.0.1:8000/) and select **Heuristic Baseline** or **Bundled Double DQN**. To try a short training session, choose **Quick test** in the training panel. Use **Test & Tune** to evaluate a model.

## How it works

- **JavaScript and HTML Canvas** draw the board and preview the next piece. HTML and CSS provide the controls for playing, training, and testing.
- **Double DQN** learns to score placements from board features. The [bundled model](web/models/dqn_model.json) lets you watch a trained agent immediately.
- **Web Workers** run training games in parallel while the interface stays responsive.
- **Node.js** runs the [training](scripts/train_dqn.js) and [evaluation](scripts/evaluate_agents.js) scripts from the command line.
- **Python** provides a second game engine and terminal demos for random and heuristic players.

## Try the heuristic player

```bash
python3 scripts/play_heuristic_tetris.py
```

Run the [browser smoke test](tests/browser_smoke_test.js) with `node tests/browser_smoke_test.js`.
