const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

const script = fs.readFileSync(path.join(__dirname, "../src/qq_voice_bridge/templates/admin.js"), "utf8");
const tokenKey = "qq_bridge_admin_token";

function storage(initialValue) {
  const values = new Map(initialValue ? [[tokenKey, initialValue]] : []);
  return {
    getItem: key => values.get(key) ?? null,
    setItem: (key, value) => values.set(key, value),
    removeItem: key => values.delete(key),
  };
}

async function testAuthenticationLifecycle() {
  const requests = [];
  const nodes = new Map();
  const listeners = {};
  const polls = new Set();
  const localStorage = storage("token-A");
  const sessionStorage = storage("old-session-token");
  const getNode = id => {
    if (!nodes.has(id)) nodes.set(id, {
      value: "",
      textContent: "",
      listeners: {},
      replaceChildren() {},
      classList: { add() {}, toggle() {} },
      addEventListener(type, listener) { this.listeners[type] = listener; },
    });
    return nodes.get(id);
  };
  const context = vm.createContext({
    AbortController, DOMException, Headers,
    document: {
      getElementById: getNode, querySelectorAll: () => [], querySelector: () => null,
      createElement: () => ({}),
    },
    window: {
      localStorage, sessionStorage,
      addEventListener: (type, listener) => { listeners[type] = listener; },
    },
    setInterval: callback => polls.add(callback) && callback,
    clearInterval: callback => polls.delete(callback),
    setTimeout: () => {},
    clearTimeout: () => {},
    fetch: (url, options) => new Promise(resolve => requests.push({ url, options, resolve })),
  });
  vm.runInContext(script, context);
  const run = code => vm.runInContext(code, context);
  const tick = () => new Promise(resolve => setImmediate(resolve));
  run("renderStatus = () => { document.getElementById('accountId').textContent = 'rendered'; }");
  const tokenInput = getNode("adminToken");
  assert.equal(tokenInput.value, "token-A");
  assert.equal(polls.size, 1);

  const status = requests.shift();
  let finishStatus;
  status.resolve({ ok: true, status: 200, json: () => new Promise(resolve => { finishStatus = resolve; }) });
  await tick();
  assert.equal(typeof finishStatus, "function");
  const initialGeneration = run("authGeneration");
  localStorage.removeItem(tokenKey);
  listeners.storage({ storageArea: localStorage, key: tokenKey, newValue: null });
  assert.equal(tokenInput.value, "");
  assert.equal(sessionStorage.getItem(tokenKey), null);
  assert.equal(polls.size, 0);
  assert.ok(status.options.signal.aborted);
  assert.ok(run("authGeneration") > initialGeneration);
  finishStatus({});
  await tick();
  assert.equal(getNode("accountId").textContent, "-");

  tokenInput.value = "token-A";
  getNode("rememberDevice").checked = true;
  tokenInput.listeners.input();
  const login = run("loadStatus(true)");
  requests.shift().resolve({ ok: true, status: 200, json: async () => ({}) });
  await login;
  assert.equal(getNode("accountId").textContent, "rendered");

  const persona = getNode("savePersonaBtn").listeners.click();
  const pendingPersona = requests.shift();
  let finishPersona;
  pendingPersona.resolve({ ok: true, status: 200, json: () => new Promise(resolve => { finishPersona = resolve; }) });
  await tick();
  assert.equal(typeof finishPersona, "function");
  const mode = getNode("saveModeBtn").listeners.click();
  const pendingMode = requests.shift();
  listeners.pagehide();
  localStorage.setItem(tokenKey, "token-B");
  listeners.pageshow({ persisted: true });
  assert.equal(tokenInput.value, "");
  assert.equal(polls.size, 0);
  assert.ok(pendingPersona.options.signal.aborted);
  assert.ok(pendingMode.options.signal.aborted);
  assert.equal(requests.length, 0);

  tokenInput.value = "token-A";
  tokenInput.listeners.input();
  finishPersona({});
  let parsed = false;
  pendingMode.resolve({ ok: false, status: 401, json: async () => { parsed = true; } });
  await Promise.all([persona, mode]);
  assert.equal(parsed, false);
  assert.equal(run("rejectedToken"), null);
  assert.equal(getNode("personaMsg").textContent, "");
  assert.equal(getNode("saveMsg").textContent, "");
}

testAuthenticationLifecycle().catch(error => {
  console.error(error);
  process.exitCode = 1;
});
