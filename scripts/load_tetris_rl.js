"use strict";

const fs = require("fs");
const path = require("path");
const vm = require("vm");

function loadTetrisRL(files = ["engine.js", "rl_env.js"]) {
  const context = { console, Math };
  vm.createContext(context);

  for (const file of files) {
    const scriptPath = path.resolve(__dirname, "../web", file);
    const source = fs.readFileSync(scriptPath, "utf8");
    vm.runInContext(source, context, { filename: scriptPath });
  }

  return context.TetrisRL;
}

module.exports = {
  loadTetrisRL,
};
