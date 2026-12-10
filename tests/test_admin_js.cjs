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
      children: [],
      replaceChildren(...children) { this.children = children; },
      append(...children) { this.children.push(...children); },
      classList: { add() {}, toggle() {} },
      addEventListener(type, listener) { this.listeners[type] = listener; },
    });
    return nodes.get(id);
  };
  const context = vm.createContext({
    AbortController, DOMException, Headers,
    document: {
      getElementById: getNode, querySelectorAll: () => [], querySelector: () => null,
      createElement: () => ({
        value: "", children: [], listeners: {},
        append(...children) { this.children.push(...children); },
        addEventListener(type, listener) { this.listeners[type] = listener; },
      }),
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
  getNode("rememberDevice").checked = true;
  tokenInput.listeners.input();
  finishPersona({});
  let parsed = false;
  pendingMode.resolve({ ok: false, status: 401, json: async () => { parsed = true; } });
  await Promise.all([persona, mode]);
  assert.equal(parsed, false);
  assert.equal(run("rejectedToken"), null);
  assert.equal(getNode("personaMsg").textContent, "");
  assert.equal(getNode("saveMsg").textContent, "");

  run(`renderStatus = data => renderGroupPolicies(data);
    var groupStatusFixture = {
      allowed_group_ids: ["88", "99"], group_policies: { "99": { muted: true } },
      group_policy_defaults: { muted: false, keyword_enabled: true, chime_enabled: true,
        chime_cooldown_sec: 30, chime_prob: 0.25, chime_min_msgs: 3, other_cooldown_sec: 15,
        vip_cooldown_sec: 5, repeat_enabled: true, repeat_cooldown_sec: 60,
        poke_enabled: true, summary_enabled: true }
    };`);
  const refresh = run("loadStatus(true)");
  requests.shift().resolve({ ok: true, status: 200, json: async () => run("groupStatusFixture") });
  await refresh;
  const selector = getNode("groupPolicyGroup");
  const badge = getNode("groupPolicyBadge");
  const msg = getNode("groupPolicyMsg");
  const field = key => run(`groupPolicyInputs.get("${key}")`);
  assert.deepEqual(selector.children.map(option => option.value), ["88", "99"]);
  assert.equal(badge.textContent, "跟随全局");
  selector.value = "99";
  selector.listeners.change();
  assert.equal(badge.textContent, "已静音");
  assert.equal(field("muted").value, "true");
  selector.value = "88";
  selector.listeners.change();
  assert.equal(getNode("groupPolicyFields").children.length, 12);
  assert.equal(field("chime_prob").placeholder, "全局 0.25");
  getNode("groupPolicyPreset").listeners.click();
  assert.equal(field("keyword_enabled").value, "false");
  assert.equal(field("other_cooldown_sec").value, "120");
  assert.match(msg.textContent, /保存/);
  run("renderGroupPolicies(groupStatusFixture)");
  assert.equal(field("other_cooldown_sec").value, "120");

  const save = getNode("groupPolicySave").listeners.click();
  const pendingSave = requests.shift();
  const body = JSON.parse(pendingSave.options.body);
  assert.equal(pendingSave.url, "/api/group-policy");
  assert.equal(pendingSave.options.headers.get("Authorization"), "Bearer token-A");
  assert.deepEqual(body, { group_id: "88", policy: {
    muted: false, keyword_enabled: false, chime_enabled: false, other_cooldown_sec: 120,
    repeat_enabled: false, poke_enabled: false,
  } });
  pendingSave.resolve({ ok: true, status: 200, json: async () => ({
    group_policies: { "88": body.policy, "99": { muted: true } },
  }) });
  await save;
  assert.equal(badge.textContent, "已自定义");

  const reset = getNode("groupPolicyReset").listeners.click();
  const pendingReset = requests.shift();
  assert.deepEqual(JSON.parse(pendingReset.options.body), { group_id: "88", reset: true });
  pendingReset.resolve({ ok: true, status: 200, json: async () => ({
    group_policies: { "99": { muted: true } },
  }) });
  await reset;
  assert.equal(badge.textContent, "跟随全局");
  assert.equal(field("other_cooldown_sec").value, "");
  run("renderGroupPolicies({ ...groupStatusFixture, allowed_group_ids: [] })");
  assert.ok(getNode("groupPolicySave").disabled);
  assert.match(msg.textContent, /白名单/);
  run("renderGroupPolicies(groupStatusFixture)");
  getNode("groupPolicyMute").listeners.click();
  assert.equal(field("muted").value, "true");
  const staleSave = getNode("groupPolicySave").listeners.click();
  const staleRequest = requests.shift();
  let finishSave;
  staleRequest.resolve({ ok: true, status: 200, json: () => new Promise(resolve => { finishSave = resolve; }) });
  await tick();
  assert.equal(typeof finishSave, "function");
  localStorage.removeItem(tokenKey);
  listeners.storage({ storageArea: localStorage, key: tokenKey, newValue: null });
  assert.ok(staleRequest.options.signal.aborted);
  finishSave({ group_policies: { "88": { muted: true } } });
  await staleSave;
  assert.deepEqual(selector.children, []);
  assert.equal(badge.textContent, "");
  assert.equal(msg.textContent, "");
  assert.equal(getNode("groupPolicyFields").children.length, 0);
  assert.equal(run("groupPolicyInputs.size"), 0);
}

testAuthenticationLifecycle().catch(error => {
  console.error(error);
  process.exitCode = 1;
});
