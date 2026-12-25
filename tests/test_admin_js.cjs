const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

const templates = path.join(__dirname, "../src/qq_voice_bridge/templates");
const html = fs.readFileSync(path.join(templates, "admin.html"), "utf8");
const scripts = Array.from(html.matchAll(/<script src="\/assets\/([\w-]+\.js)" defer><\/script>/g), m => m[1]);
assert.deepEqual([...scripts].sort(), fs.readdirSync(templates).filter(name => name.endsWith(".js")).sort());
assert.ok(scripts.indexOf("admin-soma.js") < scripts.indexOf("admin-status.js"));
assert.ok(!/<script(?!\s+src=)|\son[a-z]+\s*=/i.test(html), "admin HTML must use same-origin scripts and bound events");
for (const filename of scripts) {
  assert.ok(!/\binnerHTML\b/.test(fs.readFileSync(path.join(templates, filename), "utf8")), filename);
}
function loadScripts(context) {
  for (const filename of scripts) {
    vm.runInContext(fs.readFileSync(path.join(templates, filename), "utf8"), context, { filename });
  }
}
const tokenKey = "qq_bridge_admin_token";

function storage(initialValue) {
  const values = new Map(initialValue ? [[tokenKey, initialValue]] : []);
  return {
    getItem: key => values.get(key) ?? null,
    setItem: (key, value) => values.set(key, value),
    removeItem: key => values.delete(key),
  };
}

function respondDashboard(requests) {
  const voice = requests.shift();
  assert.equal(voice.url, "/api/voice-media/status");
  const rule = { max_chars: 80, cooldown_sec: 1, max_per_window: 3, window_sec: 20,
    max_consecutive: 2, skip_code_formula_url: true };
  const status = {
    tts: { service_status: "ready", total: 4, success_rate: 0.75, avg_latency_ms: 80,
      failure_reasons: { timeout: 1 }, circuit_state: "closed" },
    temp_files: { file_count: 3, total_bytes: 1048576 },
    voice_policy: { max_concurrency: 2, max_queue: 4, timeout_sec: 30, circuit_failure_threshold: 3,
      circuit_cooldown_sec: 60, fallback_to_text: true, warmup_enabled: false,
      smart_strategy_enabled: true, private: rule, group: rule },
    temp_policy: { ttl_sec: 600, cleanup_interval_sec: 120, max_bytes: 3145729 },
  };
  voice.resolve({ ok: true, status: 200, json: async () => status });
  const backups = requests.shift();
  assert.equal(backups.url, "/api/long-memory/backups");
  backups.resolve({ ok: true, status: 200, json: async () => ({
    backups: [{ name: "snapshot.db", created_at: "2026-12-01T08:00:00Z", size_bytes: 2048, verified: true }],
    policy: { keep_count: 2, max_age_days: 30 }, safety_note: "代码版本回滚不恢复用户数据",
  }) });
  if (requests[0]?.url === "/api/dialogue/policy") {
    const dlgPol = requests.shift();
    dlgPol.resolve({ ok: true, status: 200, json: async () => ({
      dialogue_policy: {
        mode: "natural", conciseness: "balanced", emotion_enabled: true,
        emotion_intensity: "normal", multi_bubble_preference: "auto", sticker_frequency: "normal",
      },
    }) });
  }
  if (requests[0]?.url === "/api/dialogue/decisions") {
    const dlgDec = requests.shift();
    dlgDec.resolve({ ok: true, status: 200, json: async () => ({ decisions: [] }) });
  }
  assert.equal(requests[0]?.url, "/api/proactive/status");
  requests.shift().resolve({ ok: true, status: 200,
    json: async () => ({ policy: { enabled: false, paused: false }, stats: {}, decisions: [], groups: [] }) });
  assert.equal(requests[0]?.url, "/api/scheduler/tasks");
  requests.shift().resolve({ ok: true, status: 200, json: async () => ({ tasks: [], available: true }) });
  assert.equal(requests[0]?.url, "/api/ops/overview");
  requests.shift().resolve({ ok: true, status: 200, json: async () => ({}) });
  assert.ok(!requests.some(request => request.url.startsWith("/api/soma/")),
    "Soma only fetches after its section is opened or enters the viewport");
  return status;
}

async function testAuthenticationLifecycle() {
  const requests = [];
  const revoked = [];
  const created = [];
  class Element {
    constructor() {
      this.value = "";
      this.children = [];
      this.classList = { toggle() {} };
      this.listeners = {};
    }
    get firstChild() { return this.children[0]; }
    append(...children) { this.children.push(...children); }
    replaceChildren(...children) { this.children = children; }
    setAttribute(key, value) { this[key] = value; }
    addEventListener(type, listener) { this.listeners[type] = listener; }
  }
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
    AbortController, DOMException, Headers, Node: Element,
    URL: {
      createObjectURL: blob => { created.push(blob); return "blob:" + created.length; },
      revokeObjectURL: url => revoked.push(url),
    },
    document: {
      getElementById: getNode, querySelectorAll: () => [], querySelector: () => null,
      createElement: () => new Element(),
    },
    window: {
      localStorage, sessionStorage, confirm: () => true,
      addEventListener(type, listener) {
        const previous = listeners[type];
        listeners[type] = previous ? event => { previous(event); listener(event); } : listener;
      },
    },
    setInterval: callback => polls.add(callback) && callback,
    clearInterval: callback => polls.delete(callback),
    setTimeout: () => {},
    clearTimeout: () => {},
    fetch: (url, options) => new Promise(resolve => requests.push({ url, options, resolve })),
  });
  loadScripts(context);
  const run = code => vm.runInContext(code, context);
  const tick = () => new Promise(resolve => setImmediate(resolve));
  run("var renderFullStatus = renderStatus; renderStatus = () => { document.getElementById('accountId').textContent = 'rendered'; }");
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
  const limitedLogin = run("loadStatus(true)");
  requests.shift().resolve({ ok: false, status: 429 });
  await limitedLogin;
  assert.equal(run("authenticated"), false);
  assert.equal(tokenInput.value, "token-A");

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
        poke_enabled: true, summary_enabled: true, llm_route: "default", long_memory_enabled: false,
        bilibili_enabled: true, image_gen_enabled: false,
        digest_enabled: false, digest_time: "23:00",
        digest_target: "group", digest_private_qq: "", digest_min_msgs: 15 },
      allowed_private_qq: ["123", "456"], session: { connected: true, authorized: true }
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
  assert.equal(getNode("groupPolicyFields").children.length, 18);
  assert.deepEqual(field("llm_route").children.map(option => option.value), ["", "default", "agy"]);
  run('renderPresets({"陪伴": "温柔"})');
  field("persona_preset").value = "陪伴";
  field("persona_preset").listeners.input();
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
    repeat_enabled: false, poke_enabled: false, persona_preset: "陪伴",
  } });
  pendingSave.resolve({ ok: true, status: 200, json: async () => ({
    group_policies: { "88": body.policy, "99": { muted: true } },
  }) });
  await save;
  assert.equal(badge.textContent, "已自定义");

  const trial = getNode("digestTrigger");
  const setDigest = (id, value) => {
    const node = getNode(id);
    node[id === "digestEnabled" ? "checked" : "value"] = value;
    node.listeners.input();
  };
  assert.equal(getNode("digestTime").value, "23:00");
  assert.equal(getNode("digestRecipient").disabled, true);
  setDigest("digestEnabled", true);
  setDigest("digestTarget", "private");
  assert.equal(getNode("digestRecipient").disabled, false);
  assert.deepEqual(getNode("digestRecipient").children.map(item => item.value), ["", "123", "456"]);
  setDigest("digestRecipient", "456");
  setDigest("digestTime", "22:30");
  setDigest("digestMin", "25");
  assert.ok(trial.disabled);
  const savingDigest = getNode("groupPolicySave").listeners.click();
  const saveDigest = requests.shift();
  const savedPolicy = JSON.parse(saveDigest.options.body).policy;
  assert.deepEqual(savedPolicy, { ...body.policy, digest_enabled: true, digest_target: "private",
    digest_time: "22:30", digest_private_qq: "456", digest_min_msgs: 25 });
  saveDigest.resolve({ ok: true, status: 200, json: async () => ({ group_policies: { "88": savedPolicy } }) });
  await savingDigest;
  assert.equal(trial.disabled, false);
  const triggering = trial.listeners.click();
  assert.ok(trial.disabled);
  const trigger = requests.shift();
  assert.equal(trigger.url, "/api/group-digest/trigger");
  assert.equal(trigger.options.headers.get("Authorization"), "Bearer token-A");
  assert.deepEqual(JSON.parse(trigger.options.body), { group_id: "88", expected_target: "private:456" });
  trigger.resolve({ ok: true, status: 200, json: async () => ({ status: "queued" }) });
  await triggering;
  assert.match(getNode("digestStatus").textContent, /排队/);
  run('renderGroupPolicies({ ...groupStatusFixture, digest_status: { "88": { date: "2026-12-10", status: "sent", reason: "已私聊" } } })');
  assert.match(getNode("digestStatus").textContent, /已私聊/);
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
  run(`var fullStatus = {
    ...groupStatusFixture, session: { account_id: "123", connected: true, authorized: true },
    worker: {}, tts_emotions: ["soft"], tts_tuning: { speed_factor: 1.1 },
    tts_tuning_defaults: { top_k: 5 }, persona_presets: { "陪伴": "温柔" },
    memories: [{ account_id: "123", chat_key: "private:88", messages: 2, turns: 1 }]
  }; renderFullStatus(fullStatus, true)`);
  const dashboard = respondDashboard(requests);
  await tick();
  const respond = (req, data) => {
    assert.equal(req.options.headers.get("Authorization"), "Bearer token-A");
    req.resolve({ ok: true, status: 200, json: async () => data });
  };
  const metrics = () => getNode("voiceOpsMetrics").children.map(item => item.children[1].textContent);
  assert.equal(metrics().length, 8);
  assert.equal(metrics()[2], "75.0%");
  assert.equal(getNode("voiceFailureReasons").children[0].textContent, "超时 · 1 次");
  assert.equal(getNode("voicePrivateMaxChars").value, "80");
  assert.deepEqual(JSON.parse(run("JSON.stringify(collectVoiceMediaPolicy())")), {
    voice_policy: dashboard.voice_policy, temp_policy: dashboard.temp_policy,
  });
  getNode("voiceTempMaxMiB").value = "1.5";
  getNode("voiceGroupMaxChars").value = "45";
  const saveVoice = getNode("voicePolicyForm").listeners.submit();
  const policyRequest = requests.shift();
  assert.equal(policyRequest.url, "/api/voice-media/policy");
  const policy = JSON.parse(policyRequest.options.body);
  assert.equal(policy.temp_policy.max_bytes, 1572864);
  assert.equal(policy.voice_policy.group.max_chars, 45);
  respond(policyRequest, policy);
  await saveVoice;
  for (const [button, action] of Object.entries({
    voiceHealthBtn: "check_health", voiceWarmupBtn: "warmup",
    voiceResetCircuitBtn: "reset_circuit", voiceCleanupTempBtn: "cleanup_temp",
  })) {
    const task = getNode(button).listeners.click();
    const req = requests.shift();
    assert.equal(req.url, "/api/voice-media/actions");
    assert.deepEqual(JSON.parse(req.options.body), { action });
    respond(req, { ok: true, detail: action, status: { ...dashboard, temp_files: { file_count: 0 } } });
    await task;
    assert.equal(getNode("voiceOpsMsg").textContent, action);
    assert.equal(metrics()[6], "0 个");
  }
  const cells = getNode("memoryBackupRows").children[0].children;
  assert.equal(cells[0].firstChild.textContent, "snapshot.db");
  assert.equal(cells[1].firstChild, "2026-12-01 08:00:00 UTC");
  assert.equal(cells[2].firstChild, "2.0 KiB");
  assert.equal(cells[3].firstChild.textContent, "已校验");
  assert.match(getNode("memoryBackupSafetyNote").textContent, /代码版本回滚/);
  getNode("memoryBackupKeepCount").value = "4";
  const savingBackup = getNode("memoryBackupPolicyForm").listeners.submit();
  const backupRequest = requests.shift();
  assert.equal(backupRequest.url, "/api/long-memory/backup-policy");
  const retention = { keep_count: 4, max_age_days: 30 };
  assert.deepEqual(JSON.parse(backupRequest.options.body), retention);
  respond(backupRequest, { policy: retention });
  await savingBackup;
  assert.match(getNode("memoryBackupMsg").textContent, /已保存/);
  const topK = run('ttsInputs.get("top_k")');
  assert.equal(topK.placeholder, "5");
  assert.equal(topK.max, "100");
  topK.value = "9";
  topK.listeners.input();
  run("renderFullStatus(fullStatus, false)");
  assert.equal(topK.value, "9");
  const audio = getNode("ttsAudio");
  Object.assign(audio, {
    play: async () => {}, pause() {}, load() {}, removeAttribute(key) { delete this[key]; },
  });
  getNode("ttsText").value = "你好";
  getNode("ttsEmotion").value = "soft";
  const preview = () => getNode("ttsPreview").listeners.click();
  for (let i = 1; i <= 2; i++) {
    if (i === 2) {
      const speed = run('ttsInputs.get("speed_factor")');
      speed.value = "";
      speed.listeners.input();
    }
    const playing = preview();
    const request = requests.shift();
    assert.equal(request.url, "/api/tts/preview");
    assert.deepEqual(JSON.parse(request.options.body), {
      text: "你好", emotion: "soft", text_lang: "", tuning: { top_k: 9 },
      ...(i === 2 ? { unset: ["speed_factor"] } : {}),
    });
    request.resolve({ ok: true, status: 200, blob: async () => "audio" });
    await playing;
    assert.equal(audio.src, "blob:" + i);
  }
  assert.deepEqual(revoked, ["blob:1"]);
  const tuning = getNode("ttsSave").listeners.click();
  const tuningRequest = requests.shift();
  assert.equal(tuningRequest.url, "/api/tts/tuning");
  assert.deepEqual(JSON.parse(tuningRequest.options.body), { tuning: { top_k: 9 } });
  respond(tuningRequest, { tts_tuning: { top_k: 9 } });
  await tuning;

  getNode("presetSelect").value = "陪伴";
  getNode("presetSelect").listeners.change();
  assert.equal(getNode("personaInput").value, "温柔");
  const apply = getNode("presetApply").listeners.click();
  const preset = requests.shift();
  assert.equal(preset.url, "/api/persona-presets");
  assert.deepEqual(JSON.parse(preset.options.body), { action: "apply", name: "陪伴" });
  respond(preset, { persona: "温柔", persona_presets: { "陪伴": "温柔" } });
  await apply;

  const frames = [];
  context.window.requestAnimationFrame = fn => frames.push(fn);
  function flushLayout() {
    assert.equal(frames.length, 1);
    frames.shift()();
  }
  run("lastStickerSummary = {items: {}}; renderStickers()");
  flushLayout();
  context.IntersectionObserver = class { observe() {} disconnect() {} };
  run("lastStickerSummary = {items: {hello: [{ category: 'hello', name: 'hello.png' }]}}; renderStickers()");
  flushLayout();
  const view = run('toggleMemory("private:88")');
  flushLayout();
  const session = requests.shift();
  assert.equal(session.url, "/api/memory/session?chat_key=private%3A88");
  respond(session, { account_id: "123", chat_key: "private:88", revision: "snapshot",
    messages: [{ role: "user", content: "<img>", index: 0, timestamp: "now" }] });
  await view;
  flushLayout();
  run("renderFullStatus(fullStatus, false)");
  const panel = run("expandedMemory.panel");
  assert.equal(panel.firstChild.children[1].textContent, "<img>");
  assert.equal(requests.length, 0);
  const updateSummary = change => {
    context.change = change;
    run("fullStatus.memories = [{ ...fullStatus.memories[0], ...change }]; renderFullStatus(fullStatus, false)");
  };
  for (const change of [{ messages: 3 }, { last_preview: "updated" }, { revision: "new" }]) {
    updateSummary(change);
    const reload = requests.shift();
    assert.equal(reload.url, session.url);
    run("renderFullStatus(fullStatus, false)");
    assert.equal(requests.length, 0);
    const content = JSON.stringify(change);
    respond(reload, { account_id: "123", chat_key: "private:88", revision: change.revision || "snapshot",
      messages: [{ role: "user", content, index: 0, timestamp: "now" }] });
    await tick();
    assert.equal(panel.firstChild.children[1].textContent, content);
    flushLayout();
  }
  // A second status change during a detail fetch must not display the superseded response.
  updateSummary({ revision: "intermediate" });
  const pendingDetail = requests.shift();
  updateSummary({ revision: "latest" });
  assert.equal(requests.length, 0);
  const detail = revision => ({ account_id: "123", chat_key: "private:88", revision,
    messages: [{ role: "user", content: revision, index: 0, timestamp: "now" }] });
  respond(pendingDetail, detail("intermediate"));
  await tick();
  assert.equal(panel.children.some(item => item.children[1]?.textContent === "intermediate"), false);
  respond(requests.shift(), detail("latest"));
  await tick();
  assert.equal(panel.firstChild.children[1].textContent, "latest");
  flushLayout();
  const deleting = panel.firstChild.firstChild.children[2].listeners.click();
  const deletion = requests.shift();
  assert.equal(deletion.url, "/api/memory/delete-item");
  assert.deepEqual(JSON.parse(deletion.options.body), { chat_key: "private:88", index: 0, revision: "latest" });
  run("renderFullStatus({ ...fullStatus, memories: [{ ...fullStatus.memories[0], revision: 'busy' }] }, false)");
  assert.equal(requests.length, 0);
  flushLayout();

  const latePreview = preview();
  const lateAudio = requests.shift();
  let finishAudio;
  lateAudio.resolve({ ok: true, status: 200, blob: () => new Promise(resolve => { finishAudio = resolve; }) });
  await tick();
  assert.deepEqual(revoked, ["blob:1", "blob:2"]);
  getNode("presetName").value = "测试";
  const lateSave = getNode("presetSave").listeners.click();
  const latePreset = requests.shift();
  const staleSave = getNode("groupPolicySave").listeners.click();
  const staleRequest = requests.shift();
  let finishSave;
  staleRequest.resolve({ ok: true, status: 200, json: () => new Promise(resolve => { finishSave = resolve; }) });
  await tick();
  assert.equal(typeof finishSave, "function");
  localStorage.removeItem(tokenKey);
  listeners.storage({ storageArea: localStorage, key: tokenKey, newValue: null });
  assert.ok(staleRequest.options.signal.aborted);
  for (const request of [lateAudio, deletion, latePreset]) assert.ok(request.options.signal.aborted);
  finishAudio("late");
  respond(deletion, { deleted: true });
  respond(latePreset, { persona_presets: { "测试": "late" } });
  await Promise.all([latePreview, deleting, lateSave]);
  assert.equal(created.length, 2);
  assert.equal(getNode("ttsText").value, "");
  assert.equal(getNode("presetSelect").children.length, 0);
  assert.equal(getNode("memoryBody").children.length, 0);
  assert.equal(requests.length, 0);
  finishSave({ group_policies: { "88": { muted: true } } });
  await staleSave;
  assert.deepEqual(selector.children, []);
  assert.equal(badge.textContent, "");
  assert.equal(msg.textContent, "");
  assert.equal(getNode("groupPolicyFields").children.length, 0);
  assert.equal(run("groupPolicyInputs.size"), 0);

  tokenInput.value = "token-C";
  getNode("rememberDevice").checked = true;
  tokenInput.listeners.input();
  run("renderStatus = renderFullStatus");
  const relogin = run("loadStatus(true)");
  requests.shift().resolve({ ok: true, status: 200, json: async () => run("fullStatus") });
  await relogin;
  flushLayout();
  respondDashboard(requests);
  await tick();
  getNode("ttsText").value = "试听";
  const playing = preview();
  requests.shift().resolve({ ok: true, status: 200, blob: async () => "new audio" });
  await playing;
  assert.equal(audio.src, "blob:3");
  listeners.pagehide();
  assert.equal(audio.src, undefined);
  assert.deepEqual(revoked, ["blob:1", "blob:2", "blob:3"]);
  const reopening = run('toggleMemory("private:88")');
  requests.shift().resolve({ ok: true, status: 200, json: async () => ({
    account_id: "123", chat_key: "private:88", revision: "latest", messages: [],
  }) });
  await reopening;
  run("renderFullStatus({ ...fullStatus, memories: [{ ...fullStatus.memories[0], revision: 'late' }] }, false)");
  const lateRefresh = requests.shift();
  const staleDigest = trial.listeners.click();
  const pendingDigest = requests.shift();
  const pendingRefreshes = [getNode("voiceRefreshBtn").listeners.click(), getNode("refreshMemoryBackupsBtn").listeners.click()];
  const staleRequests = [requests.shift(), requests.shift()];
  let finishDigest;
  pendingDigest.resolve({ ok: true, status: 200, json: () => new Promise(resolve => { finishDigest = resolve; }) });
  await tick();
  localStorage.removeItem(tokenKey);
  listeners.storage({ storageArea: localStorage, key: tokenKey, newValue: null });
  for (const req of staleRequests) {
    assert.ok(req.options.signal.aborted);
    req.resolve({ ok: true, json: async () => ({ ...dashboard, policy: retention }) });
  }
  await Promise.all(pendingRefreshes);
  assert.equal(metrics().length, 0);
  assert.equal(getNode("voicePrivateMaxChars").value, "");
  assert.equal(getNode("memoryBackupKeepCount").value, "");
  assert.ok(getNode("voicePolicySaveBtn").disabled && getNode("saveMemoryBackupPolicyBtn").disabled);
  assert.ok(lateRefresh.options.signal.aborted);
  assert.ok(pendingDigest.options.signal.aborted);
  finishDigest({ status: "queued" });
  await staleDigest;
  assert.equal(getNode("digestStatus").textContent, "");
  assert.ok(trial.disabled);
  assert.deepEqual(getNode("digestRecipient").children, []);
  lateRefresh.resolve({ ok: true, status: 200, json: async () => ({
    account_id: "123", chat_key: "private:88", revision: "late", messages: [{ content: "stale" }],
  }) });
  await tick();
  assert.equal(getNode("memoryBody").children.length, 0);
  assert.deepEqual(revoked, ["blob:1", "blob:2", "blob:3"]);
  assert.equal(audio.src, undefined);

  await testLLMDashboard({ run, getNode, requests, listeners, tick, tokenInput, localStorage });
}

async function testLLMDashboard({ run, getNode, requests, listeners, tick, tokenInput, localStorage }) {
  const fixture = {
    scope: "account", logical_requests: 9, upstream_attempts: 4,
    actual_input_tokens: 124, actual_output_tokens: 10, estimated_input_tokens: 20,
    cached_input_tokens: 8, actual_cached_input_tokens: 8, estimated_cached_input_tokens: 3,
    cache_reported_attempts: 2, cache_unavailable_attempts: 1, upstream_cache_hit_rate: 0.5,
    application_cache_hits: 2, upstream_cache_hits: 1, coalesced: 3,
    cache_hit_rate: 0.5, average_latency_ms: 98.4, failure_rate: 0.125,
    trend: [{ bucket: "2026-12-22T18:00+08:00", logical_requests: 9, actual_input_tokens: 124 }],
    models: { "gemini:example": { upstream_attempts: 4, actual_input_tokens: 124, average_latency_ms: 98 } },
    circuits: [{ provider: "gemini", model: "example", reason: "rate_limited", retry_after_sec: 3 }],
    alerts: [
      { kind: "paid_blocked", reason: "authorization_required", ts: 1700000000, last_ts: 1700000060, count: 3 },
      { kind: "budget_denied", reason: "global", ts: 1700000000, count: 1 },
    ],
  };
  const options = [
    { id: "gemini:default", model: "default", cost_class: "unknown", is_configured_default: true },
    { id: "gemini:strong", model: "strong", cost_class: "paid" },
    { id: "gemini:locked", model: "locked", cost_class: "unknown",
      explicitly_authorized: true, authorization_locked: true },
  ];
  const cachedPolicy = {
    revision: 2,
    policy: { smart_routing_enabled: false, context_summary_enabled: true, cache_enabled: true,
      retention_days: 45,
      limits: { global: { tokens: null, calls: 0 }, groups: { "88": { calls: 2 } } } },
    candidates: options,
  };
  const next = (url, method) => {
    const request = requests.shift();
    assert.equal(request?.url, url);
    if (method) assert.equal(request.options.method, method);
    return request;
  };
  const answer = (request, json, status = 200) => request.resolve({
    ok: status < 400, status, json: async () => json,
  });
  const submit = () => getNode("llmPolicyForm").listeners.submit({ preventDefault() {} });

  tokenInput.value = "token-A";
  run("authenticated = true; syncLLMDashboard({ logical_requests: 2 }, '88')");
  answer(next("/api/llm/metrics?range=24h"), fixture);
  answer(next("/api/llm/policy"), cachedPolicy);
  await tick();
  assert.equal(getNode("llmMetrics").children[0].children[1].textContent, "9 / 4");
  assert.equal(getNode("llmMetrics").children[2].children[1].textContent, "50.0%");
  assert.match(getNode("llmMetrics").children[2].children[3].textContent,
    /实际缓存 Token 8 · 估算缓存 Token 3 · 上游未回报 1 次/);
  assert.match(getNode("llmMetrics").children[2].children[4].textContent,
    /上游命中率 50.0% · 实际回报 2 次/);
  assert.equal(getNode("llmTrend").children[0].children[1].children[0].value, 9);
  assert.equal(getNode("llmTrend").children[0].children[2].children[0].value, 124);
  assert.equal(getNode("llmModels").children[0].children[0].children[0], "gemini:example");
  assert.match(getNode("llmAlerts").children[0].textContent, /限流/);
  assert.match(getNode("llmAlerts").children[1].textContent, /×3/);
  assert.doesNotMatch(getNode("llmAlerts").children[2].textContent, /×/);
  assert.equal(getNode("llmGlobalCalls").value, "0");
  assert.equal(getNode("llmPaidModels").children[0].children[0].checked, false);
  assert.equal(getNode("llmPaidModels").children[2].children[0].disabled, true);
  const retentionPreset = getNode("llmRetentionPreset");
  const retentionCustom = getNode("llmRetentionCustom");
  const retentionDays = getNode("llmRetentionDays");
  assert.equal(retentionPreset.value, "custom");
  assert.equal(retentionCustom.hidden, false);
  assert.equal(retentionDays.value, "45");
  assert.equal(retentionDays.disabled, false);
  assert.equal(retentionDays.required, true);
  retentionPreset.value = "30";
  retentionPreset.listeners.change();
  assert.equal(retentionCustom.hidden, true);
  assert.equal(retentionDays.disabled, true);
  assert.equal(retentionDays.required, false);

  const range = getNode("llmRange");
  range.value = "7d";
  const oldRange = range.listeners.change();
  const stale = next("/api/llm/metrics?range=7d");
  range.value = "24h";
  const newRange = range.listeners.change();
  assert.ok(stale.options.signal.aborted);
  answer(next("/api/llm/metrics?range=24h"), fixture);
  answer(stale, { ...fixture, logical_requests: 99 });
  await Promise.all([oldRange, newRange]);
  assert.equal(getNode("llmMetrics").children[0].children[1].textContent, "9 / 4");
  range.value = "7d";
  const week = range.listeners.change();
  answer(next("/api/llm/metrics?range=7d"), { ...fixture, trend: [] });
  await week;
  assert.equal(getNode("llmTrend").children[0].textContent, "暂无统计数据");

  getNode("llmSmartRouting").checked = true;
  getNode("llmCacheEnabled").checked = false;
  getNode("llmPaidModels").children[1].children[0].checked = true;
  getNode("llmAddUser").listeners.click();
  const added = getNode("llmLimitRows").children[1];
  added.children[0].children[0].value = "789";
  added.children[1].children[0].value = "0";
  const saving = submit();
  const patch = next("/api/llm/policy", "PATCH");
  const body = JSON.parse(patch.options.body);
  assert.equal(body.revision, 2);
  assert.equal(body.policy.smart_routing_enabled, true);
  assert.equal(body.policy.cache_enabled, false);
  assert.equal(body.policy.retention_days, 30);
  assert.deepEqual(body.policy.authorized_paid_models, ["gemini:strong"]);
  assert.deepEqual(body.policy.limits.users, { "789": { tokens: 0, calls: null } });
  answer(patch, { ...cachedPolicy, revision: 3, policy: body.policy });
  await saving;
  assert.match(getNode("llmPolicyMsg").textContent, /已保存/);

  const conflict = submit();
  const conflicting = next("/api/llm/policy", "PATCH");
  assert.equal(JSON.parse(conflicting.options.body).revision, 3);
  answer(conflicting, {}, 409);
  await tick();
  answer(next("/api/llm/policy"), { ...cachedPolicy, revision: 4 });
  await conflict;
  assert.match(getNode("llmPolicyMsg").textContent, /版本冲突.*最新配置/);
  assert.equal(getNode("llmSmartRouting").checked, false);
  assert.equal(retentionPreset.value, "custom");
  assert.equal(retentionDays.value, "45");
  assert.equal(retentionCustom.hidden, false);

  const requestsBeforeInvalid = requests.length;
  retentionDays.value = "0";
  submit();
  assert.equal(requests.length, requestsBeforeInvalid);
  assert.match(getNode("llmPolicyMsg").textContent, /保留周期/);
  retentionDays.value = "3651";
  submit();
  assert.equal(requests.length, requestsBeforeInvalid);
  assert.match(getNode("llmPolicyMsg").textContent, /保留周期/);
  retentionDays.value = "45";

  const reset = getNode("llmResetCircuits").listeners.click();
  answer(next("/api/llm/reset-circuits", "POST"), { ok: true, circuits: [] });
  await tick();
  answer(next("/api/llm/metrics?range=7d"), { ...fixture, circuits: [] });
  await reset;
  assert.equal(getNode("llmResetCircuits").disabled, false);

  const pendingSave = submit();
  const pendingPatch = next("/api/llm/policy", "PATCH");
  const pendingMetrics = range.listeners.change();
  const pendingRead = next("/api/llm/metrics?range=7d");
  listeners.storage({ storageArea: localStorage, key: tokenKey + ":logout", newValue: "dashboard-logout" });
  assert.ok(pendingPatch.options.signal.aborted);
  assert.ok(pendingRead.options.signal.aborted);
  answer(pendingPatch, cachedPolicy);
  answer(pendingRead, fixture);
  await Promise.all([pendingSave, pendingMetrics]);
  assert.deepEqual(getNode("llmMetrics").children, []);
  assert.deepEqual(getNode("llmLimitRows").children, []);
  assert.equal(getNode("llmPolicyFields").disabled, true);
  assert.equal(getNode("llmPolicyMsg").textContent, "");
  assert.equal(retentionPreset.value, "90");
  assert.equal(retentionCustom.hidden, true);
  assert.equal(retentionDays.disabled, true);
}

async function testRailScrollSpy() {
  const listeners = {};
  const timers = new Map();
  const workspace = {};
  let resize;
  class ResizeObserver {
    constructor(callback) { resize = callback; }
    observe(node) { assert.equal(node, workspace); }
  }
  const navScrollCalls = [];
  const sections = {
    "sec-status": { top: 20 },
    "sec-group-policy": { top: 600 },
    "sec-stickers": { top: 1200 },
    "sec-memory": { top: 1800 },
  };
  function makeClassList(initial = []) {
    const set = new Set(initial);
    return {
      add: name => set.add(name),
      remove: name => set.delete(name),
      contains: name => set.has(name),
      toggle: (name, force) => (force === undefined ? (set.has(name) ? set.delete(name) : set.add(name)) : (force ? set.add(name) : set.delete(name))),
    };
  }
  const railLinks = [
    { href: "#sec-status", offsetLeft: 0, offsetWidth: 60, classList: makeClassList(["active"]) },
    { href: "#sec-group-policy", offsetLeft: 180, offsetWidth: 60, classList: makeClassList() },
    { href: "#sec-stickers", offsetLeft: 250, offsetWidth: 60, classList: makeClassList() },
    { href: "#sec-memory", offsetLeft: 320, offsetWidth: 60, classList: makeClassList() },
  ].map(link => ({
    ...link,
    listeners: {},
    getAttribute: key => (key === "href" ? link.href : null),
    getBoundingClientRect: () => ({ left: 80 + link.offsetLeft - railNav.scrollLeft, width: 60 }),
    offsetLeft: link.offsetLeft + 80, // Offset parent outside the scroller.
    addEventListener(type, fn) { this.listeners[type] = fn; },
  }));
  const railNav = {
    scrollWidth: 420,
    clientWidth: 220,
    scrollLeft: 50,
    getBoundingClientRect: () => ({ left: 80 }),
    scrollTo: opts => navScrollCalls.push(opts),
  };
  const railEl = { getBoundingClientRect: () => ({ height: 64 }) };
  const nodes = new Map();
  const getNode = id => {
    if (sections[id]) {
      return {
        getBoundingClientRect: () => ({ top: sections[id].top }),
        classList: makeClassList(),
        addEventListener() {},
        replaceChildren() {},
        append() {},
      };
    }
    if (!nodes.has(id)) {
      nodes.set(id, {
        value: "",
        textContent: "",
        listeners: {},
        children: [],
        replaceChildren() {},
        append() {},
        classList: makeClassList(),
        addEventListener(type, fn) { this.listeners[type] = fn; },
      });
    }
    return nodes.get(id);
  };
  const win = {
    localStorage: storage(),
    sessionStorage: storage(),
    innerHeight: 700,
    ResizeObserver,
    scrollY: 0,
    confirm: () => true,
    addEventListener: (type, fn) => { listeners[type] = fn; },
  };
  const context = vm.createContext({
    AbortController, DOMException, Headers, Node: class {},
    URL: { createObjectURL: () => "blob:0", revokeObjectURL: () => {} },
    document: {
      documentElement: { scrollHeight: 2400 },
      getElementById: getNode,
      querySelector: sel => ({ ".rail": railEl, ".rail-nav": railNav, ".workspace": workspace })[sel],
      querySelectorAll: sel => (sel === ".rail-link" ? railLinks : []),
      createElement: () => ({
        children: [], get firstChild() { return this.children[0]; },
        append(...children) { this.children.push(...children); },
        setAttribute() {}, addEventListener() {}, classList: makeClassList(),
      }),
    },
    window: win,
    setInterval: () => 0,
    clearInterval: () => {},
    setTimeout: (callback, delay) => timers.set(callback, delay) && callback,
    clearTimeout: callback => timers.delete(callback),
    fetch: () => new Promise(() => {}),
  });
  loadScripts(context);

  // Manual scroll down to Stickers section -> rail highlights Stickers and scrolls nav horizontally.
  sections["sec-status"].top = -900;
  sections["sec-group-policy"].top = -200;
  sections["sec-stickers"].top = 40;
  sections["sec-memory"].top = 620;
  win.scrollY = 920;
  listeners.scroll();
  assert.equal(railLinks[2].classList.contains("active"), true);
  assert.equal(railLinks[0].classList.contains("active"), false);
  assert.equal(navScrollCalls.at(-1).left, 170);

  railLinks[0].listeners.click();
  railLinks[3].listeners.click();
  listeners.hashchange();
  listeners.scroll();
  assert.ok(railLinks[3].classList.contains("active"));
  assert.equal(timers.size, 1);
  const [[release, delay]] = timers;
  assert.equal(delay, 650);
  timers.delete(release);
  release(); // Scroll interrupted during the lock, no more scroll events.
  assert.ok(railLinks[2].classList.contains("active"));

  sections["sec-stickers"].top = 300;
  resize();
  assert.ok(railLinks[1].classList.contains("active"));
  assert.equal(navScrollCalls.at(-1).left, 100);

  // Scrolled to bottom -> highlights the last section (Memory) even if its top is below triggerY.
  sections["sec-memory"].top = 260;
  win.scrollY = 1700;
  listeners.scroll();
  assert.equal(railLinks[3].classList.contains("active"), true);
  assert.equal(railLinks[2].classList.contains("active"), false);
  assert.equal(navScrollCalls.at(-1).left, 200);
  railLinks[0].listeners.click();
  listeners.pagehide();
  assert.equal(timers.size, 0);
}

async function testAgyModelHotSwitchAndCircuit() {
  const requests = [];
  const nodes = new Map();
  const makeClassList = () => {
    const set = new Set();
    return {
      add: name => set.add(name),
      toggle: (name, force) => (force === undefined ? (set.has(name) ? set.delete(name) : set.add(name)) : (force ? set.add(name) : set.delete(name))),
      contains: name => set.has(name),
    };
  };
  const getNode = id => {
    if (!nodes.has(id)) nodes.set(id, {
      value: "",
      textContent: "",
      disabled: false,
      checked: false,
      defaultValue: "",
      defaultChecked: false,
      listeners: {},
      children: [],
      replaceChildren(...children) { this.children = children; },
      append(...children) { this.children.push(...children); },
      classList: makeClassList(),
      addEventListener(type, listener) { this.listeners[type] = listener; },
    });
    return nodes.get(id);
  };
  class Element {
    constructor() {
      this.value = "";
      this.children = [];
      this.classList = makeClassList();
      this.listeners = {};
    }
    get firstChild() { return this.children[0]; }
    append(...children) { this.children.push(...children); }
    replaceChildren(...children) { this.children = children; }
    setAttribute(key, value) { this[key] = value; }
    addEventListener(type, listener) { this.listeners[type] = listener; }
  }
  const localStorage = storage("tok-agy");
  const sessionStorage = storage("");
  const context = vm.createContext({
    AbortController, DOMException, Headers, Node: Element,
    URL: { createObjectURL: () => "blob:1", revokeObjectURL: () => {} },
    document: {
      getElementById: getNode,
      querySelectorAll: () => [],
      querySelector: () => null,
      createElement: () => new Element(),
    },
    window: { localStorage, sessionStorage, confirm: () => true, addEventListener: () => {} },
    setInterval: () => 0,
    clearInterval: () => {},
    setTimeout: () => 0,
    clearTimeout: () => {},
    fetch: (url, options) => new Promise(resolve => requests.push({ url, options, resolve })),
  });
  loadScripts(context);
  const run = code => vm.runInContext(code, context);

  // Initial status fetch with AGY enabled + circuit open
  const initReq = requests.shift();
  assert.equal(initReq.url, "/api/status");
  initReq.resolve({
    ok: true,
    status: 200,
    json: async () => ({
      session: { connected: true, authorized: true, account_id: "10001", nickname: "Bot", reason: "ok" },
      llm_provider: "gemini",
      llm_model: "gemini-2.5-flash",
      agy_enabled: true,
      agy_model: "gemini-helium-low",
      agy_model_default: "gemini-helium-low",
      agy_model_override: "",
      agy_circuit: { open: true, remaining_sec: 120, consecutive_failures: 1, reason: "rate_limited" },
      worker: { busy: false, pending: 0, max_pending: 8 },
      memories: [],
      logs: [],
      allowed_group_ids: [],
      group_policies: {},
      group_policy_defaults: {},
      allowed_private_qq: [],
    }),
  });
  await new Promise(resolve => setImmediate(resolve));
  await new Promise(resolve => setImmediate(resolve));

  respondDashboard(requests);
  await new Promise(resolve => setImmediate(resolve));

  assert.equal(getNode("sec-agy").classList.contains("hidden"), false);
  assert.match(getNode("agyCircuitBadge").textContent, /限流退避/);
  assert.equal(getNode("agyCircuitResetBtn").disabled, false);
  assert.match(getNode("llmInfo").textContent, /熔断中/);

  // Unsaved draft in input must NOT pollute agyModelHint when resetting circuit
  getNode("agyModelCustom").value = "unsaved-draft-model";
  getNode("agyModelCustom").listeners.input();
  const rcPromise = getNode("agyCircuitResetBtn").listeners.click();
  const rcReq = requests.shift();
  assert.equal(rcReq.url, "/api/agy/reset-circuit");
  rcReq.resolve({
    ok: true,
    status: 200,
    json: async () => ({
      agy_circuit: { open: false, remaining_sec: 0, consecutive_failures: 0, reason: "" },
    }),
  });
  await rcPromise;
  assert.equal(getNode("agyModelHint").textContent.includes("unsaved-draft-model"), false);
  // Drain status reload queued by reset-circuit
  requests.shift();

  // Switch model via preset select and click save
  getNode("agyModelPreset").value = "gemini-helium-medium";
  getNode("agyModelPreset").listeners.change();
  assert.equal(getNode("agyModelCustom").value, "gemini-helium-medium");
  const savePromise = getNode("agyModelSaveBtn").listeners.click();
  const modelReq = requests.shift();
  assert.equal(modelReq.url, "/api/agy/model");
  assert.deepEqual(JSON.parse(modelReq.options.body), { model: "gemini-helium-medium" });
  modelReq.resolve({
    ok: true,
    status: 200,
    json: async () => ({
      agy_model: "gemini-helium-medium",
      agy_model_override: "gemini-helium-medium",
      agy_model_default: "gemini-helium-low",
      agy_circuit: { open: false, remaining_sec: 0, consecutive_failures: 0, reason: "" },
    }),
  });
  await savePromise;
  assert.match(getNode("agyModelMsg").textContent, /gemini-helium-medium/);
  assert.equal(getNode("agyCircuitResetBtn").disabled, true);

  // Logout clears AGY panel & hint text cleanly
  run('showUnauthenticated("logged out")');
  assert.equal(getNode("sec-agy").classList.contains("hidden"), true);
  assert.equal(getNode("agyModelCustom").value, "");
  assert.equal(getNode("agyModelHint").textContent.includes("gemini-4-"), false);
  assert.equal(getNode("agyModelSaveBtn").disabled, true);
}

async function testPhase3MultiBubbleAndLongMemoryCategories() {
  const requests = [];
  class Element {
    constructor(tag) {
      this.tagName = tag;
      this.value = "";
      this.checked = false;
      this.defaultChecked = false;
      this.textContent = "";
      this.children = [];
      this.classList = {
        _set: new Set(),
        add(c) { this._set.add(c); },
        toggle(c, force) {
          if (force === undefined) {
            if (this._set.has(c)) this._set.delete(c);
            else this._set.add(c);
          } else if (force) this._set.add(c);
          else this._set.delete(c);
        },
        contains(c) { return this._set.has(c); },
      };
      this.listeners = {};
    }
    get firstChild() { return this.children[0]; }
    append(...children) { this.children.push(...children); }
    replaceChildren(...children) { this.children = children; }
    setAttribute(key, value) { this[key] = value; }
    addEventListener(type, listener) { this.listeners[type] = listener; }
  }
  const nodes = new Map();
  const getNode = id => {
    if (!nodes.has(id)) nodes.set(id, new Element("div"));
    return nodes.get(id);
  };
  const localStorage = storage("token-P3");
  const sessionStorage = storage("");
  const context = vm.createContext({
    AbortController, DOMException, Headers, Node: Element,
    URL: { createObjectURL: () => "blob:1", revokeObjectURL: () => {} },
    document: {
      getElementById: getNode,
      querySelectorAll: () => [],
      querySelector: () => null,
      createElement: tag => new Element(tag),
    },
    window: {
      localStorage, sessionStorage, confirm: () => true,
      addEventListener: () => {},
    },
    setInterval: () => 1,
    clearInterval: () => {},
    setTimeout: () => 1,
    clearTimeout: () => {},
    fetch: (url, options) => new Promise(resolve => requests.push({ url, options, resolve })),
  });
  loadScripts(context);
  const run = code => vm.runInContext(code, context);

  const statusReq = requests.shift();
  statusReq.resolve({
    ok: true,
    status: 200,
    json: async () => ({
      session: { connected: true, authorized: true, account_id: "10001", nickname: "Bot", reason: "ok" },
      current_mode: "text",
      multi_bubble_enabled: true,
      llm_provider: "gemini",
      llm_model: "gemini-2.5-flash",
      worker: { busy: false, pending: 0, max_pending: 8 },
      memories: [],
      logs: [],
      allowed_group_ids: ["30001"],
      allowed_private_qq: ["20001"],
      group_policies: {},
      group_policy_defaults: {},
      long_memory_summary: { total_facts: 1, chats: [{ chat_key: "group:30001", count: 1 }] },
    }),
  });
  await new Promise(resolve => setImmediate(resolve));
  await new Promise(resolve => setImmediate(resolve));

  assert.equal(getNode("multiBubbleInput").checked, true);

  // Drain auto-triggered GET /api/long-memory and verify badges render
  const lmReq = requests.shift();
  assert.equal(lmReq.url, "/api/long-memory");
  lmReq.resolve({
    ok: true,
    status: 200,
    json: async () => ({
      facts: [
        {
          id: 7,
          chat_key: "group:30001",
          content: "群里管加班叫炼丹",
          source: "manual",
          scope: "public",
          category: "slang",
          updated_at: "2026-12-14T12:00:00Z",
        },
      ],
    }),
  });
  await new Promise(resolve => setImmediate(resolve));
  assert.equal(getNode("longMemoryList").children.length, 1);
  respondDashboard(requests);
  await new Promise(resolve => setImmediate(resolve));

  // Submit mode save sends multi_bubble_enabled
  getNode("multiBubbleInput").checked = false;
  const modeSave = getNode("saveModeBtn").listeners.click();
  const modeReq = requests.shift();
  assert.equal(modeReq.url, "/api/mode");
  assert.equal(JSON.parse(modeReq.options.body).multi_bubble_enabled, false);
  modeReq.resolve({
    ok: true,
    status: 200,
    json: async () => ({ account_id: "10001", mode: "text", version: 2, multi_bubble_enabled: false }),
  });
  await new Promise(resolve => setImmediate(resolve));
  const reloadStatusReq = requests.shift();
  assert.equal(reloadStatusReq.url, "/api/status");
  reloadStatusReq.resolve({
    ok: true,
    status: 200,
    json: async () => ({
      session: { connected: true, authorized: true, account_id: "10001", nickname: "Bot", reason: "ok" },
      current_mode: "text",
      multi_bubble_enabled: false,
      llm_provider: "gemini",
      llm_model: "gemini-2.5-flash",
      worker: { busy: false, pending: 0, max_pending: 8 },
      memories: [],
      logs: [],
      allowed_group_ids: ["30001"],
      allowed_private_qq: ["20001"],
      group_policies: {},
      group_policy_defaults: {},
      long_memory_summary: { total_facts: 0, chats: [] },
    }),
  });
  await new Promise(resolve => setImmediate(resolve));
  respondDashboard(requests);
  await modeSave;
  assert.equal(getNode("multiBubbleInput").checked, false);

  // Mode save failure rolls back multiBubbleInput to lastSavedMultiBubble
  getNode("multiBubbleInput").checked = true;
  const failedModeSave = getNode("saveModeBtn").listeners.click();
  const failedModeReq = requests.shift();
  failedModeReq.resolve({
    ok: false,
    status: 500,
    json: async () => ({ error: "server boom" }),
  });
  await failedModeSave;
  assert.equal(getNode("multiBubbleInput").checked, false);

  // Private chat locks category selector to 'fact' and disables it; group chat unlocks it
  getNode("longMemoryChatSelect").value = "private:20001";
  getNode("longMemoryChatSelect").listeners.change();
  assert.equal(getNode("longMemoryCategorySelect").value, "fact");
  assert.equal(getNode("longMemoryCategorySelect").disabled, true);

  // Submit long memory add sends selected category for group chat
  getNode("longMemoryChatSelect").value = "group:30001";
  getNode("longMemoryChatSelect").listeners.change();
  assert.equal(getNode("longMemoryCategorySelect").disabled, false);
  getNode("longMemoryCategorySelect").value = "member";
  getNode("longMemoryInput").value = "群友#1234爱喝美式";
  const addLm = getNode("addLongMemoryBtn").listeners.click();
  const addReq = requests.shift();
  assert.equal(addReq.url, "/api/long-memory/add");
  assert.deepEqual(JSON.parse(addReq.options.body), {
    chat_key: "group:30001",
    content: "群友#1234爱喝美式",
    category: "member",
    kind: "fact",
    pinned: false,
    retention: "normal",
  });
  addReq.resolve({ ok: true, status: 200, json: async () => ({ fact: { id: 8 } }) });
  await new Promise(resolve => setImmediate(resolve));
  await new Promise(resolve => setImmediate(resolve));
  // Drain reload request
  const reloadLm = requests.shift();
  assert.equal(reloadLm.url, "/api/long-memory");
  reloadLm.resolve({ ok: true, status: 200, json: async () => ({ facts: [] }) });
  await addLm;

  const fixture = {
    id: 8, revision: "9007199254740993", status: "active", chat_key: "group:30001",
    content: "<b>合成咖啡记忆</b>", source: "manual", kind: "preference", category: "member",
    subject_id: "20002", pinned: false, retention: "normal", importance: 0.9, expires_at: null,
    updated_at: "2026-12-14T12:00:00Z",
  };
  const respondMemory = (request, facts, next_cursor = null) => request.resolve({
    ok: true, status: 200, json: async () => ({
      account_id: "10001", facts, next_cursor, counts: { conflict: 1, duplicate: 2, expired: 3 },
      telemetry: { recall_queries: 3, recall_hits: 2, recall_skipped: 1, injected_facts: 2, estimated_injected_tokens: 40 },
    }),
  });
  getNode("longMemoryChatFilter").value = "group:30001";
  getNode("longMemoryStatusFilter").value = "active";
  getNode("longMemoryKindFilter").value = "preference";
  getNode("longMemorySubjectFilter").value = "20002";
  getNode("longMemoryTimeFilter").value = "24";
  getNode("longMemorySearch").value = "咖啡 & 茶";
  const filterJob = getNode("longMemoryFilters").listeners.submit({ preventDefault() {} });
  const filtered = requests.shift();
  const params = new URL(filtered.url, "http://localhost").searchParams;
  assert.equal(params.get("search"), "咖啡 & 茶");
  assert.equal(params.get("chat_key"), "group:30001");
  assert.equal(params.get("status"), "active");
  assert.equal(params.get("kind"), "preference");
  assert.equal(params.get("subject_id"), "20002");
  assert.equal(params.get("since_hours"), "24");
  assert.equal(filtered.options.headers.get("X-Memory-Account"), "10001");
  respondMemory(filtered, [fixture], 8);
  await filterJob;
  assert.equal(getNode("longMemoryList").firstChild.children[1].textContent, fixture.content);
  assert.equal(getNode("longMemoryList").firstChild.children[1].children.length, 0);
  assert.equal(getNode("longMemoryStats").children[4].children[1].textContent, "40");
  assert.equal(getNode("longMemoryStatusCounts").children[1].textContent, "重复 2");
  const moreJob = getNode("loadMoreLongMemoryBtn").listeners.click();
  const more = requests.shift();
  assert.equal(new URL(more.url, "http://localhost").searchParams.get("cursor"), "8");
  respondMemory(more, [{ ...fixture, id: 7 }]);
  await moreJob;
  assert.equal(getNode("longMemoryList").children.length, 2);
  assert.equal(getNode("loadMoreLongMemoryBtn").hidden, true);

  const action = label => getNode("longMemoryList").firstChild.children[3].children.find(btn => btn.textContent === label);
  action("编辑").listeners.click();
  const editor = getNode("longMemoryList").firstChild.children[3];
  editor.children[0].firstChild.value = "编辑后的咖啡记忆";
  const editJob = editor.listeners.submit({ preventDefault() {} });
  const update = requests.shift();
  assert.equal(update.url, "/api/long-memory/update");
  assert.equal(JSON.parse(update.options.body).revision, fixture.revision);
  assert.equal(JSON.parse(update.options.body).content, "编辑后的咖啡记忆");
  update.resolve({ ok: false, status: 409, json: async () => ({ error: "revision conflict" }) });
  await new Promise(resolve => setImmediate(resolve));
  const afterConflict = requests.shift();
  assert.ok(afterConflict.url.startsWith("/api/long-memory?"));
  assert.match(getNode("longMemoryMsg").textContent, /版本已变化/);
  respondMemory(afterConflict, [{ ...fixture, revision: 5 }]);
  await editJob;

  async function mutate(label, endpoint, next, expected = {}) {
    const job = action(label).listeners.click();
    const request = requests.shift();
    assert.equal(request.url, "/api/long-memory/" + endpoint);
    assert.deepEqual(JSON.parse(request.options.body), { id: fixture.id, ...expected });
    request.resolve({ ok: true, status: 200, json: async () => ({ ok: true }) });
    await new Promise(resolve => setImmediate(resolve));
    respondMemory(requests.shift(), [next]);
    await job;
  }
  await mutate("置顶", "pin", { ...fixture, revision: 6, pinned: true }, { revision: 5, pinned: true });
  await mutate("归档", "archive", { ...fixture, revision: 7, status: "archived" }, { revision: 6 });
  await mutate("恢复", "restore", { ...fixture, revision: 8, status: "conflict" }, { revision: 7 });
  await mutate("采用此条", "resolve-conflict", { ...fixture, revision: 9, status: "duplicate", merge_available: true }, { revision: 8 });
  await mutate("合并重复", "merge-duplicate", { ...fixture, revision: 10, status: "duplicate", merge_available: false }, { revision: 9 });
  const deleteJob = action("删除").listeners.click();
  const pendingDelete = requests.shift();
  assert.equal(pendingDelete.url, "/api/long-memory/delete");
  assert.equal(JSON.parse(pendingDelete.options.body).revision, 10);

  // Logout resets and disables multiBubbleInput & category select cleanly
  run('showUnauthenticated("bye")');
  assert.equal(pendingDelete.options.signal.aborted, true);
  pendingDelete.resolve({ ok: true, status: 200, json: async () => ({ deleted: true }) });
  await deleteJob;
  assert.equal(requests.length, 0);
  assert.equal(getNode("multiBubbleInput").checked, false);
  assert.equal(getNode("multiBubbleInput").disabled, true);
  assert.equal(getNode("longMemoryCategorySelect").value, "fact");
  assert.equal(getNode("longMemoryCategorySelect").disabled, true);
}

async function testPhase4MediaToolsAndGroupPolicies() {
  const requests = [];
  class Element {
    constructor(tag = "") {
      this.tagName = tag;
      this.value = "";
      this.textContent = "";
      this.checked = false;
      this.disabled = false;
      this.children = [];
      this.listeners = {};
      this.classList = { add() {}, remove() {}, toggle() {} };
    }
    get firstChild() { return this.children[0]; }
    append(...children) { this.children.push(...children); }
    replaceChildren(...children) { this.children = children; }
    setAttribute(key, value) { this[key] = value; }
    addEventListener(type, listener) { this.listeners[type] = listener; }
  }
  const nodes = new Map();
  const listeners = {};
  const localStorage = storage("phase4-token");
  const sessionStorage = storage();
  const getNode = id => {
    if (!nodes.has(id)) nodes.set(id, new Element(id));
    return nodes.get(id);
  };
  const context = vm.createContext({
    AbortController, DOMException, Headers, Node: Element,
    URL: { createObjectURL: () => "blob:1", revokeObjectURL() {} },
    document: {
      getElementById: getNode,
      querySelectorAll: () => [],
      querySelector: () => null,
      createElement: tag => new Element(tag),
      createElementNS: () => new Element("svg"),
    },
    window: {
      localStorage, sessionStorage, confirm: () => true,
      addEventListener: (type, listener) => { listeners[type] = listener; },
    },
    setInterval: () => 1,
    clearInterval: () => {},
    setTimeout: () => {},
    clearTimeout: () => {},
    fetch: (url, options) => new Promise(resolve => requests.push({ url, options, resolve })),
  });
  loadScripts(context);
  const run = code => vm.runInContext(code, context);
  const tick = () => new Promise(resolve => setImmediate(resolve));

  const statusReq = requests.shift();
  assert.equal(statusReq.url, "/api/status");
  statusReq.resolve({
    ok: true,
    status: 200,
    json: async () => ({
      session: { connected: true, authorized: true, account_id: "10001", nickname: "Bot", reason: "ok" },
      current_mode: "text",
      llm_provider: "gemini",
      llm_model: "gemini-2.5-flash",
      worker: { busy: false, pending: 0, max_pending: 4 },
      memories: [],
      logs: [],
      allowed_group_ids: ["88888"],
      allowed_private_qq: ["20001"],
      group_policies: { "88888": { image_gen_enabled: true } },
      group_policy_defaults: {
        muted: false, keyword_enabled: true, chime_enabled: true,
        chime_cooldown_sec: 30, chime_prob: 0.25, chime_min_msgs: 3,
        other_cooldown_sec: 15, vip_cooldown_sec: 5, repeat_enabled: true,
        repeat_cooldown_sec: 60, poke_enabled: true, summary_enabled: true,
        llm_route: "default", long_memory_enabled: false,
        bilibili_enabled: true, image_gen_enabled: false,
        digest_enabled: false, digest_time: "23:00",
        digest_target: "group", digest_private_qq: "", digest_min_msgs: 15,
      },
      media_tools: {
        bilibili_enabled: true,
        bilibili_cover_vision_enabled: false,
        image_gen_enabled: false,
        image_gen_scope: "group_opt_in",
        image_gen_provider: "gemini",
        image_gen_configured: true,
        image_gen_global_daily_limit: 20,
        image_gen_group_daily_limit: 5,
        image_gen_user_cooldown_sec: 60,
      },
      image_gen_quota: { day: "2026-12-17", global_used: 3, global_limit: 20, in_flight: 0, group_used: {} },
    }),
  });
  await tick();
  await tick();
  respondDashboard(requests);
  await tick();

  assert.equal(getNode("bilibiliEnabledInput").checked, true);
  assert.equal(getNode("bilibiliCoverVisionInput").checked, false);
  assert.equal(getNode("imageGenEnabledInput").checked, false);
  assert.equal(getNode("imageGenScopeSelect").value, "group_opt_in");
  assert.equal(getNode("imageGenGlobalLimitInput").value, "20");
  assert.equal(getNode("mediaQuotaBadge").textContent, "今日生图 3/20");
  assert.match(getNode("mediaToolsHint").textContent, /gemini/);
  assert.equal(run('groupPolicyInputs.get("bilibili_enabled").value'), "");
  assert.equal(run('groupPolicyInputs.get("image_gen_enabled").value'), "true");

  // Empty numeric input must be rejected (never silently converted to 0)
  getNode("imageGenGlobalLimitInput").value = "";
  await getNode("saveMediaToolsBtn").listeners.click();
  assert.equal(requests.length, 0);
  assert.match(getNode("mediaToolsMsg").textContent, /不能为空/);
  getNode("imageGenGlobalLimitInput").value = "20";

  // Save updated media tools (only changed fields are submitted, preserving other tabs' edits)
  getNode("bilibiliCoverVisionInput").checked = true;
  getNode("imageGenEnabledInput").checked = true;
  getNode("imageGenScopeSelect").value = "owner_only";
  getNode("imageGenGlobalLimitInput").value = "12";
  getNode("imageGenGroupLimitInput").value = "3";
  getNode("imageGenCooldownInput").value = "90.5";
  const saving = getNode("saveMediaToolsBtn").listeners.click();
  const postReq = requests.shift();
  assert.equal(postReq.url, "/api/media-tools");
  assert.deepEqual(JSON.parse(postReq.options.body), {
    bilibili_cover_vision_enabled: true,
    image_gen_enabled: true,
    image_gen_scope: "owner_only",
    image_gen_global_daily_limit: 12,
    image_gen_group_daily_limit: 3,
    image_gen_user_cooldown_sec: 90.5,
  });
  postReq.resolve({
    ok: true,
    status: 200,
    json: async () => ({
      media_tools: {
        bilibili_enabled: true,
        bilibili_cover_vision_enabled: true,
        image_gen_enabled: true,
        image_gen_scope: "owner_only",
        image_gen_provider: "gemini",
        image_gen_configured: true,
        image_gen_global_daily_limit: 12,
        image_gen_group_daily_limit: 3,
        image_gen_user_cooldown_sec: 90.5,
      },
      image_gen_quota: { day: "2026-12-17", global_used: 3, global_limit: 12, in_flight: 0, group_used: {} },
    }),
  });
  await saving;
  assert.equal(getNode("mediaQuotaBadge").textContent, "今日生图 3/12");
  assert.match(getNode("mediaToolsMsg").textContent, /已保存/);

  // Unsaved single-field media draft survives status sync and only sends that field
  getNode("bilibiliCoverVisionInput").checked = false;
  getNode("bilibiliCoverVisionInput").listeners.change();
  run('renderMediaTools({ media_tools: { bilibili_enabled: false, bilibili_cover_vision_enabled: true, image_gen_enabled: false, image_gen_scope: "owner_only", image_gen_global_daily_limit: 12, image_gen_group_daily_limit: 3, image_gen_user_cooldown_sec: 90.5 }, image_gen_quota: { global_used: 3, global_limit: 12, in_flight: 0 } }, false)');
  assert.equal(getNode("bilibiliCoverVisionInput").checked, false);
  assert.equal(getNode("bilibiliEnabledInput").checked, false);
  assert.equal(getNode("imageGenEnabledInput").checked, false);

  // Cross-tab logout aborts in-flight /api/media-tools and clears controls (including non-remembered session via logout marker)
  const staleSave = getNode("saveMediaToolsBtn").listeners.click();
  const staleReq = requests.shift();
  assert.deepEqual(JSON.parse(staleReq.options.body), { bilibili_cover_vision_enabled: false });
  let finishStale;
  staleReq.resolve({ ok: true, status: 200, json: () => new Promise(resolve => { finishStale = resolve; }) });
  await tick();
  listeners.storage({ storageArea: localStorage, key: `${tokenKey}:logout`, newValue: "1700000-abc" });
  assert.ok(staleReq.options.signal.aborted);
  finishStale({ media_tools: { image_gen_enabled: true }, image_gen_quota: { global_used: 9, global_limit: 9 } });
  await staleSave;
  assert.equal(getNode("imageGenEnabledInput").checked, false);
  assert.equal(getNode("saveMediaToolsBtn").disabled, true);
  assert.equal(getNode("mediaQuotaBadge").textContent, "今日生图 —");
  assert.equal(getNode("mediaToolsMsg").textContent, "");
}

async function testPhase5DialoguePolicyAndRailAffordance() {
  const requests = [];
  class Element {
    constructor() {
      this.value = "";
      this.checked = false;
      this.disabled = false;
      this.textContent = "";
      this.children = [];
      this.attrs = {};
      this.classSet = new Set();
      this.classList = {
        add: c => this.classSet.add(c),
        remove: c => this.classSet.delete(c),
        toggle: (c, force) => (force === undefined ? (this.classSet.has(c) ? this.classSet.delete(c) : this.classSet.add(c)) : (force ? this.classSet.add(c) : this.classSet.delete(c))),
        contains: c => this.classSet.has(c),
      };
      this.listeners = {};
    }
    get firstChild() { return this.children[0]; }
    append(...children) { this.children.push(...children); }
    replaceChildren(...children) { this.children = children; }
    setAttribute(k, v) { this.attrs[k] = String(v); }
    addEventListener(type, fn) { this.listeners[type] = fn; }
  }
  const nodes = new Map();
  const getNode = id => {
    if (!nodes.has(id)) nodes.set(id, new Element());
    return nodes.get(id);
  };
  const railNav = new Element();
  railNav.scrollWidth = 520;
  railNav.clientWidth = 280;
  railNav.scrollLeft = 40;
  const localStorage = storage("token-p5");
  const sessionStorage = storage("");
  const context = vm.createContext({
    AbortController, DOMException, Headers, Node: Element, Date,
    URL: { createObjectURL: () => "blob:1", revokeObjectURL: () => {} },
    document: {
      getElementById: getNode,
      querySelectorAll: () => [],
      querySelector: sel => (sel === ".rail-nav" ? railNav : null),
      createElement: () => new Element(),
    },
    window: {
      localStorage, sessionStorage, confirm: () => true,
      addEventListener: () => {},
    },
    setInterval: () => 1, clearInterval: () => {}, setTimeout: () => {}, clearTimeout: () => {},
    fetch: (url, options) => new Promise(resolve => requests.push({ url, options, resolve })),
  });
  loadScripts(context);
  const run = code => vm.runInContext(code, context);
  assert.equal(railNav.attrs["data-scroll-left"], "true");
  assert.equal(railNav.attrs["data-scroll-right"], "true");

  // Authenticate and load dialogue policy + sanitized decisions
  requests.length = 0;
  run("authenticated = true;");
  const loading = run("refreshDialoguePanel(true)");
  const polReq = requests.shift();
  const decReq = requests.shift();
  assert.equal(polReq.url, "/api/dialogue/policy");
  assert.equal(decReq.url, "/api/dialogue/decisions");
  polReq.resolve({
    ok: true, status: 200,
    json: async () => ({
      dialogue_policy: {
        mode: "natural", conciseness: "concise", emotion_enabled: true,
        emotion_intensity: "subtle", multi_bubble_preference: "single", sticker_frequency: "low",
      },
    }),
  });
  decReq.resolve({
    ok: true, status: 200,
    json: async () => ({
      decisions: [{
        timestamp: 1734930000, chat_type: "private", mode: "natural",
        intent: "seeking_comfort", emotion: "caring", length_tier: "medium",
        memory_mode: "injected", bubble_plan: "single", sticker_gate: "low",
        anti_repeat_flags: ["ending_question"],
      }],
    }),
  });
  await loading;
  assert.equal(getNode("dialogueModeSelect").value, "natural");
  assert.equal(getNode("dialogueConcisenessSelect").value, "concise");
  assert.equal(getNode("dialogueDecisionsBody").children.length, 1);

  // Switch to raw mode disables natural-only sub-controls and saves
  getNode("dialogueModeSelect").value = "raw";
  getNode("dialogueModeSelect").listeners.change();
  assert.equal(getNode("dialogueConcisenessSelect").disabled, true);
  const saving = getNode("dialoguePolicySaveBtn").listeners.click();
  const saveReq = requests.shift();
  assert.equal(saveReq.url, "/api/dialogue/policy");
  assert.equal(JSON.parse(saveReq.options.body).dialogue_policy.mode, "raw");
  saveReq.resolve({
    ok: true, status: 200,
    json: async () => ({ dialogue_policy: { mode: "raw", conciseness: "concise", emotion_enabled: true, emotion_intensity: "subtle", multi_bubble_preference: "single", sticker_frequency: "low" } }),
  });
  await saving;
  assert.equal(getNode("dialogueModeBadge").textContent, "原始模式");

  // Logout clears state
  run("clearDialogueUI()");
  assert.equal(getNode("dialogueModeBadge").textContent, "");

  // The phase 6 dashboard loads policy first, then account-scoped tasks.
  const resolveRequest = (url, data) => {
    const request = requests.shift();
    assert.equal(request.url, url);
    request.resolve({ ok: true, status: 200, json: async () => data });
    return request;
  };
  const flush = () => new Promise(resolve => setImmediate(resolve));
  run('proactiveDashboard.refresh("10001", true)');
  resolveRequest("/api/proactive/status", { policy: { enabled: false, paused: false }, groups: [], decisions: [] });
  const task = { task_id: "synthetic-task", kind: "reminder", chat_type: "private", target_id: "[已隐藏]",
    schedule_type: "interval", schedule_spec: { seconds: 30, start_at: 1800000030 },
    timezone: "Asia/Shanghai", missed_policy: "skip", max_catchup_sec: 3600,
    next_run_at: 1800000030, status: "active", content_masked: "[已隐藏]" };
  resolveRequest("/api/scheduler/tasks", { tasks: [task], available: true });
  await flush();
  assert.equal(getNode("proactivePauseBtn").disabled, false);
  const pause = getNode("proactivePauseBtn").listeners.click();
  const pauseRequest = resolveRequest("/api/proactive/pause", { policy: { enabled: false, paused: true } });
  assert.deepEqual(JSON.parse(pauseRequest.options.body), { paused: true });
  await pause;
  assert.equal(getNode("proactivePauseBtn").textContent, "恢复主动消息");

  const taskRow = getNode("schedulerTasksBody").firstChild;
  assert.equal(taskRow.children[4].attrs["data-label"], "内容");
  assert.equal(taskRow.children[4].firstChild, "[已隐藏]");
  taskRow.children[5].firstChild.children[1].listeners.click();
  assert.equal(getNode("schedulerContent").value, "");
  assert.equal(getNode("schedulerContent").required, false);
  const edit = getNode("schedulerTaskForm").listeners.submit({ preventDefault() {} });
  const editRequest = resolveRequest("/api/scheduler/tasks/update", { task });
  assert.deepEqual(JSON.parse(editRequest.options.body), {
    task_id: task.task_id, missed_policy: "skip", use_llm: false,
  });
  await flush();
  resolveRequest("/api/scheduler/tasks", { tasks: [task], available: true });
  await edit;

  assert.ok(scripts.indexOf("admin-ops.js") < scripts.indexOf("admin-status.js"));
  assert.match(html, /href="#sec-status"[\s\S]*?href="#sec-ops"/);
  railNav.scrollLeft = -3;
  railNav.listeners.scroll();
  assert.equal(railNav.attrs["data-scroll-left"], "false");
  railNav.scrollLeft = 240;
  railNav.listeners.scroll();
  assert.equal(railNav.attrs["data-scroll-right"], "false");
  getNode("tabDiagnostics").listeners.click();
  assert.equal(getNode("tabDiagnostics").attrs["aria-selected"], "true");
  assert.equal(getNode("opsOverview").hidden, true);
  const diagnostic = { errors: [{ recovery_status: "archived", signature: "hidden" }], traces: [] };
  resolveRequest("/api/ops/diagnostics", diagnostic);
  await flush();
  assert.equal(getNode("opsErrors").children[1].textContent, "暂无记录");
  getNode("opsArchived").checked = true;
  getNode("opsArchived").listeners.change();
  resolveRequest("/api/ops/diagnostics", diagnostic);
  await flush();
  assert.equal(getNode("opsErrors").children[1].className, "ops-table");
  getNode("tabTrends").listeners.click();
  const late = requests.shift();
  assert.match(late.url, /^\/api\/ops\/trends/);
  run("opsDashboard.clear()");
  assert.ok(late.options.signal.aborted);
  late.resolve({ ok: true, json: async () => ({}) });
  await flush();
  assert.equal(getNode("opsErrors").children.length, 0);
  assert.equal(getNode("opsMsg").textContent, "");
  assert.equal(getNode("opsOverview").hidden, false);

  const checking = getNode("configSelfCheckBtn").listeners.click();
  const checkRequest = requests.shift();
  assert.equal(checkRequest.url, "/api/config/self-check");
  run("authenticated = false; authGeneration++; proactiveDashboard.clear()");
  assert.ok(checkRequest.options.signal.aborted);
  checkRequest.resolve({ ok: true, status: 200, json: async () => ({ overall: "error" }) });
  await checking;
  assert.equal(getNode("configSelfCheckResults").children.length, 0);
  assert.equal(getNode("schedulerTasksBody").children.length, 0);
}

async function testMobileNavReclickHistoryAndReducedMotion() {
  const listeners = {};
  const timers = new Map();
  const scrollCalls = [];
  const pushes = [];
  const navScrollCalls = [];
  let reduced = false;
  let hash = "";
  const workspace = {};
  let resize;
  class ResizeObserver {
    constructor(callback) { resize = callback; }
    observe(node) { assert.equal(node, workspace); }
  }
  const sections = {
    "sec-status": { top: 100 },
    "sec-ops": { top: 800 },
    "sec-memory": { top: 1500 },
  };
  function makeClassList(initial = []) {
    const set = new Set(initial);
    return {
      add: name => set.add(name),
      remove: name => set.delete(name),
      contains: name => set.has(name),
      toggle: (name, force) => (force === undefined ? (set.has(name) ? set.delete(name) : set.add(name)) : (force ? set.add(name) : set.delete(name))),
    };
  }
  const railNav = {
    scrollWidth: 420,
    clientWidth: 220,
    scrollLeft: 40,
    getBoundingClientRect: () => ({ left: 80 }),
    scrollTo: opts => navScrollCalls.push(opts),
  };
  const railLinks = [
    { href: "#sec-status", offsetLeft: 0, offsetWidth: 60, classList: makeClassList(["active"]) },
    { href: "#sec-ops", offsetLeft: 160, offsetWidth: 60, classList: makeClassList() },
    { href: "#sec-memory", offsetLeft: 260, offsetWidth: 60, classList: makeClassList() },
  ].map(link => ({
    ...link,
    listeners: {},
    getAttribute: key => (key === "href" ? link.href : null),
    getBoundingClientRect: () => ({ left: 80 + link.offsetLeft - railNav.scrollLeft, width: 60 }),
    addEventListener(type, fn) { this.listeners[type] = fn; },
  }));
  const railEl = { getBoundingClientRect: () => ({ height: 64 }) };
  const nodes = new Map();
  const getNode = id => {
    if (sections[id]) {
      return {
        getBoundingClientRect: () => ({ top: sections[id].top }),
        classList: makeClassList(),
        addEventListener() {},
        replaceChildren() {},
        append() {},
      };
    }
    if (!nodes.has(id)) {
      nodes.set(id, {
        value: "",
        textContent: "",
        listeners: {},
        children: [],
        replaceChildren() {},
        append() {},
        classList: makeClassList(),
        addEventListener(type, fn) { this.listeners[type] = fn; },
      });
    }
    return nodes.get(id);
  };
  const win = {
    localStorage: storage(),
    sessionStorage: storage(),
    innerHeight: 700,
    ResizeObserver,
    scrollY: 500,
    confirm: () => true,
    location: {
      get hash() { return hash; },
      set hash(value) { hash = value; },
    },
    history: {
      pushState: (_state, _title, url) => {
        pushes.push(url);
        if (typeof url === "string" && url.startsWith("#")) hash = url;
      },
    },
    matchMedia: query => ({ matches: query.includes("prefers-reduced-motion") && reduced }),
    getComputedStyle: () => ({ scrollMarginTop: "68px" }),
    scrollTo: opts => scrollCalls.push(opts),
    addEventListener: (type, fn) => { listeners[type] = fn; },
  };
  const context = vm.createContext({
    AbortController, DOMException, Headers, Node: class {},
    URL: { createObjectURL: () => "blob:0", revokeObjectURL: () => {} },
    document: {
      documentElement: { scrollHeight: 3000 },
      getElementById: getNode,
      querySelector: sel => ({ ".rail": railEl, ".rail-nav": railNav, ".workspace": workspace })[sel],
      querySelectorAll: sel => (sel === ".rail-link" ? railLinks : []),
      createElement: () => ({
        children: [], get firstChild() { return this.children[0]; },
        append(...children) { this.children.push(...children); },
        setAttribute() {}, addEventListener() {}, classList: makeClassList(),
      }),
    },
    window: win,
    setInterval: () => 0,
    clearInterval: () => {},
    setTimeout: (callback, delay) => timers.set(callback, delay) && callback,
    clearTimeout: callback => timers.delete(callback),
    fetch: () => new Promise(() => {}),
  });
  loadScripts(context);

  const click = (index) => railLinks[index].listeners.click({ preventDefault() {} });
  // First click updates the hash and scrolls below the sticky bar using scroll-margin-top.
  click(0);
  assert.deepEqual(pushes, ["#sec-status"]);
  assert.equal(scrollCalls.at(-1).top, 100 + 500 - 68);
  assert.equal(scrollCalls.at(-1).behavior, "smooth");

  // Re-clicking the already-active anchor still scrolls back to the section header,
  // and reduced-motion users get instant scrolling.
  reduced = true;
  click(0);
  assert.deepEqual(pushes, ["#sec-status"]);
  assert.equal(scrollCalls.at(-1).top, 100 + 500 - 68);
  assert.equal(scrollCalls.at(-1).behavior, "auto");
  assert.ok(railLinks[0].classList.contains("active"));

  click(1);
  assert.deepEqual(pushes, ["#sec-status", "#sec-ops"]);
  assert.equal(scrollCalls.at(-1).top, 800 + 500 - 68);
  assert.equal(scrollCalls.at(-1).behavior, "auto");
  assert.ok(railLinks[1].classList.contains("active"));

  // Browser back/forward navigation scrolls to the hash target and syncs the active link.
  hash = "#sec-status";
  listeners.popstate();
  assert.ok(railLinks[0].classList.contains("active"));
  assert.equal(scrollCalls.at(-1).top, 100 + 500 - 68);
  assert.equal(scrollCalls.at(-1).behavior, "auto");

  hash = "#sec-memory";
  listeners.hashchange();
  assert.ok(railLinks[2].classList.contains("active"));
  assert.equal(scrollCalls.at(-1).top, 1500 + 500 - 68);
  assert.equal(scrollCalls.at(-1).behavior, "auto");

  listeners.pagehide();
  assert.equal(timers.size, 0);
}

async function testHiddenPollGatingAndVisibilityRefresh() {
  const requests = [];
  const docListeners = {};
  const polls = [];
  class Element {
    constructor() {
      this.value = "";
      this.checked = false;
      this.disabled = false;
      this.textContent = "";
      this.children = [];
      this.listeners = {};
      this.classList = { add() {}, remove() {}, toggle() {}, contains() { return false; } };
    }
    get firstChild() { return this.children[0]; }
    append(...children) { this.children.push(...children); }
    replaceChildren(...children) { this.children = children; }
    setAttribute(key, value) { this[key] = value; }
    addEventListener(type, listener) { this.listeners[type] = listener; }
  }
  const nodes = new Map();
  const getNode = id => {
    if (!nodes.has(id)) {
      nodes.set(id, {
        value: "",
        textContent: "",
        checked: false,
        defaultChecked: false,
        defaultValue: "",
        selectedIndex: 0,
        disabled: false,
        listeners: {},
        children: [],
        replaceChildren(...children) { this.children = children; },
        append(...children) { this.children.push(...children); },
        classList: { add() {}, remove() {}, toggle() {}, contains() { return false; } },
        addEventListener(type, listener) { this.listeners[type] = listener; },
      });
    }
    return nodes.get(id);
  };
  const document = {
    hidden: true,
    getElementById: getNode,
    querySelectorAll: () => [],
    querySelector: () => null,
    createElement: () => new Element(),
    addEventListener(type, listener) { docListeners[type] = listener; },
  };
  const context = vm.createContext({
    AbortController, DOMException, Headers, Node: Element,
    URL: { createObjectURL: () => "blob:1", revokeObjectURL: () => {} },
    document,
    window: {
      localStorage: storage("token-poll"), sessionStorage: storage(""),
      confirm: () => true, addEventListener: () => {},
    },
    setInterval: callback => { polls.push(callback); return polls.length; },
    clearInterval: () => {},
    setTimeout: () => 0,
    clearTimeout: () => {},
    fetch: (url, options) => new Promise(resolve => requests.push({ url, options, resolve })),
  });
  loadScripts(context);
  const run = code => vm.runInContext(code, context);
  const flush = async () => {
    await new Promise(resolve => setImmediate(resolve));
    await new Promise(resolve => setImmediate(resolve));
  };
  run("renderStatus = () => {}");
  assert.equal(polls.length, 1);
  assert.equal(typeof docListeners.visibilitychange, "function");

  const initial = requests.shift();
  assert.equal(initial.url, "/api/status");
  initial.resolve({ ok: true, status: 200, json: async () => ({}) });
  await flush();
  assert.equal(requests.length, 0);

  // Hidden tabs must not auto-poll.
  document.hidden = true;
  polls[0]();
  await flush();
  assert.equal(requests.length, 0);

  // Becoming visible triggers an immediate refresh even when a poll was skipped.
  document.hidden = false;
  docListeners.visibilitychange();
  const visibleReq = requests.shift();
  assert.equal(visibleReq.url, "/api/status");
  visibleReq.resolve({ ok: true, status: 200, json: async () => ({}) });
  await flush();

  // Visible tabs resume periodic polling without creating duplicate intervals.
  assert.equal(polls.length, 1);
  polls[0]();
  const pollReq = requests.shift();
  assert.equal(pollReq.url, "/api/status");
  pollReq.resolve({ ok: true, status: 200, json: async () => ({}) });
  await flush();
}

async function testOpsLoggingAndCostEstimationUI() {
  const requests = [];
  class Element {
    constructor(tag) {
      this.tagName = String(tag || "div").toUpperCase();
      this.value = "";
      this.checked = false;
      this.disabled = false;
      this.textContent = "";
      this.children = [];
      this.attrs = {};
      this.classSet = new Set();
      this.listeners = {};
      this.open = false;
      this.classList = {
        add: c => this.classSet.add(c),
        remove: c => this.classSet.delete(c),
        toggle: (c, force) => (force === undefined ? (this.classSet.has(c) ? this.classSet.delete(c) : this.classSet.add(c)) : (force ? this.classSet.add(c) : this.classSet.delete(c))),
        contains: c => this.classSet.has(c),
      };
    }
    get firstChild() { return this.children[0]; }
    append(...children) { this.children.push(...children); }
    replaceChildren(...children) { this.children = children; }
    setAttribute(key, value) { this.attrs[key] = String(value); if (key === "id") this.id = String(value); }
    addEventListener(type, listener) { this.listeners[type] = listener; }
  }
  const nodes = new Map();
  const getNode = id => {
    if (!nodes.has(id)) nodes.set(id, new Element("div"));
    return nodes.get(id);
  };
  const context = vm.createContext({
    AbortController, DOMException, Headers, Node: Element, Date,
    URL: { createObjectURL: () => "blob:1", revokeObjectURL: () => {} },
    document: {
      getElementById: getNode,
      querySelectorAll: () => [],
      querySelector: () => null,
      createElement: tag => new Element(tag),
    },
    window: {
      localStorage: storage(), sessionStorage: storage(""),
      confirm: () => true, addEventListener: () => {},
    },
    setInterval: () => 0, clearInterval: () => {}, setTimeout: () => 0, clearTimeout: () => {},
    fetch: (url, options) => new Promise(resolve => requests.push({ url, options, resolve })),
  });
  loadScripts(context);
  const run = code => vm.runInContext(code, context);
  const flush = async () => {
    await new Promise(resolve => setImmediate(resolve));
    await new Promise(resolve => setImmediate(resolve));
  };
  const findAll = (root, predicate, found = []) => {
    if (!root || typeof root !== "object") return found;
    if (predicate(root)) found.push(root);
    for (const child of root.children || []) findAll(child, predicate, found);
    return found;
  };
  const collectText = (root, out = []) => {
    if (typeof root === "string") { out.push(root); return out; }
    if (!root || typeof root !== "object") return out;
    if (root.textContent) out.push(String(root.textContent));
    for (const child of root.children || []) collectText(child, out);
    return out;
  };
  const textOf = node => collectText(node).join(" ");
  const byId = (root, id) => findAll(root, node => node.id === id)[0];

  run("authenticated = true;");
  run("opsDashboard.refresh('10001', true)");
  const overviewReq = requests.shift();
  assert.equal(overviewReq.url, "/api/ops/overview");
  const overviewFixture = {
    online: true, status: "healthy", uptime_sec: 7200,
    components: { onebot: { status: "healthy" }, llm: { status: "healthy" } },
    today: { total: 5, success_rate: 0.8, avg_ms: 12, p50_ms: 10, p95_ms: 20, stage_avg_ms: {} },
    llm: { upstream_attempts: 3, actual_input_tokens: 1, actual_output_tokens: 2,
      estimated_input_tokens: 0, estimated_output_tokens: 0, cache_hit_rate: 0.5,
      today: { calls: 1, tokens: 3 }, limits: {} },
    tts: { total: 1, success_rate: 1, queued: 0, degraded: 0 },
    proactive: { paused: false, sent: 0, blocked: {} },
    temp_files: { file_count: 0, total_bytes: 0 },
    scheduled_tasks: 0, memory_count: 0, sqlite_bytes: 0, disk_free_bytes: 1048576,
    stage_avg_ms: {}, tasks: [],
    logging: {
      mode: "rotating_file", enabled: true, file_name: "bridge.log",
      active_bytes: 2048, rotated_count: 2, total_bytes: 6144,
      max_bytes: 1048576, backup_count: 5, redaction_enabled: true,
    },
  };
  overviewReq.resolve({ ok: true, status: 200, json: async () => overviewFixture });
  await flush();
  const overviewText = textOf(getNode("opsOverview"));
  assert.match(overviewText, /文件轮转/);
  assert.match(overviewText, /2\.0 KiB/);
  assert.match(overviewText, /6\.0 KiB/);
  assert.match(overviewText, /轮转 2 个/);
  assert.match(overviewText, /1\.00 MiB/);
  assert.match(overviewText, /保留 5 份/);

  getNode("opsRefresh").listeners.click();
  const overviewReq2 = requests.shift();
  assert.equal(overviewReq2.url, "/api/ops/overview");
  overviewReq2.resolve({ ok: true, status: 200, json: async () => ({
    ...overviewFixture,
    logging: { ...overviewFixture.logging, mode: "stream_only", enabled: false },
  }) });
  await flush();
  assert.match(textOf(getNode("opsOverview")), /标准输出/);

  const baseTrends = {
    service_availability: { onebot: 0.9 }, error_types: ["timeout"],
    by_model: { "model-a": { calls: 2, tokens: 100 } },
    by_scene: { summary: { calls: 1, tokens: 40 } },
    items: [], total: 0, page_size: 24,
  };
  getNode("tabTrends").listeners.click();
  const disabledReq = requests.shift();
  assert.match(disabledReq.url, /^\/api\/ops\/trends/);
  disabledReq.resolve({ ok: true, status: 200, json: async () => ({
    ...baseTrends,
    cost_estimation: { enabled: false, currency: "USD", disclaimer: "参考估算（未启用）",
      total_estimated_cost: null, has_unknown: false, by_model: {} },
  }) });
  await flush();
  let trendText = textOf(getNode("opsTrendData"));
  assert.match(trendText, /未启用/);
  assert.match(trendText, /仅本地参考估算，非真实账单/);
  assert.deepEqual(
    findAll(getNode("opsTrendData"), node => node.tagName === "TH").map(node => node.textContent).slice(0, 3),
    ["模型", "调用", "Token 用量"],
  );

  getNode("tabTrends").listeners.click();
  const enabledReq = requests.shift();
  assert.match(enabledReq.url, /^\/api\/ops\/trends/);
  enabledReq.resolve({ ok: true, status: 200, json: async () => ({
    ...baseTrends,
    by_model: { "model-a": { calls: 2, tokens: 100 }, "model-unknown": { calls: 1, tokens: 5 } },
    cost_estimation: {
      enabled: true, currency: "CNY", disclaimer: "仅本地参考估算，非真实账单",
      total_estimated_cost: 1.23, has_unknown: true,
      by_model: {
        "model-a": { calls: 2, input_tokens: 60, output_tokens: 40, cached_input_tokens: 0,
          status: "estimated", billing_mode: "pay_as_you_go", estimated_cost: 1.23,
          currency: "CNY", is_estimate: true },
        "model-unknown": { calls: 1, status: "unknown", billing_mode: "unknown",
          estimated_cost: null, currency: "CNY", is_estimate: true },
      },
    },
  }) });
  await flush();
  trendText = textOf(getNode("opsTrendData"));
  assert.match(trendText, /合计 1\.23 CNY/);
  assert.match(trendText, /含未知模型/);
  const headings = findAll(getNode("opsTrendData"), node => node.tagName === "TH").map(node => node.textContent);
  assert.ok(headings.includes("参考成本"));
  assert.match(trendText, /1\.23 CNY/);
  assert.match(trendText, /未知/);

  const details = byId(getNode("opsTrendData"), "opsCostDetails");
  assert.ok(details);
  details.open = true;
  details.listeners.toggle();
  const pricingReq = requests.shift();
  assert.equal(pricingReq.url, "/api/ops/cost-pricing");
  pricingReq.resolve({ ok: true, status: 200, json: async () => ({
    policy: { enabled: true, currency: "CNY", models: {
      "model-a": { billing_mode: "pay_as_you_go", input_per_1m: 2, output_per_1m: 4, cached_input_per_1m: 0.5 },
    } }, revision: 3,
  }) });
  await flush();
  const root = getNode("opsTrendData");
  const form = byId(root, "opsCostForm");
  const enabledInput = byId(root, "opsCostEnabled");
  const currencySelect = byId(root, "opsCostCurrency");
  const modelInput = byId(root, "opsCostModel");
  const modeSelect = byId(root, "opsCostBillingMode");
  const inputRate = byId(root, "opsCostInputPer1m");
  const outputRate = byId(root, "opsCostOutputPer1m");
  const cachedRate = byId(root, "opsCostCachedInputPer1m");
  const applyBtn = byId(root, "opsCostApplyModel");
  const msg = byId(root, "opsCostMsg");
  assert.equal(enabledInput.checked, true);
  assert.equal(currencySelect.value, "CNY");

  const editBtn = findAll(root, node => node.tagName === "BUTTON" && node.textContent === "编辑")[0];
  assert.ok(editBtn);
  editBtn.listeners.click();
  assert.equal(modelInput.value, "model-a");
  assert.equal(modeSelect.value, "pay_as_you_go");
  assert.equal(inputRate.value, "2");

  enabledInput.checked = false;
  currencySelect.value = "USD";
  modelInput.value = "new-model";
  modeSelect.value = "free";
  inputRate.value = "";
  outputRate.value = "";
  cachedRate.value = "";
  applyBtn.listeners.click();
  assert.match(msg.textContent, /已更新/);

  form.listeners.submit({ preventDefault() {} });
  const saveReq = requests.shift();
  assert.equal(saveReq.url, "/api/ops/cost-pricing");
  assert.equal(saveReq.options.method, "POST");
  const body = JSON.parse(saveReq.options.body);
  assert.equal(body.expected_revision, 3);
  assert.equal(body.policy.enabled, false);
  assert.equal(body.policy.currency, "USD");
  assert.deepEqual(body.policy.models["new-model"], {
    billing_mode: "free", input_per_1m: null, output_per_1m: null, cached_input_per_1m: null,
  });
  assert.deepEqual(body.policy.models["model-a"], {
    billing_mode: "pay_as_you_go", input_per_1m: 2, output_per_1m: 4, cached_input_per_1m: 0.5,
  });
  saveReq.resolve({ ok: true, status: 200, json: async () => ({ policy: body.policy, revision: 4 }) });
  await flush();
  assert.match(msg.textContent, /已保存/);
}

async function testSomaDashboard() {
  const requests = [];
  const timers = new Set();
  const nodes = new Map();
  let intersect;
  class Element {
    constructor(tag = "") {
      this.tag = tag;
      this.children = [];
      this.listeners = {};
      this.attributes = {};
      this.value = "";
      this.textContent = "";
    }
    append(...children) { this.children.push(...children); }
    replaceChildren(...children) { this.children = children; }
    addEventListener(type, listener) { this.listeners[type] = listener; }
    setAttribute(key, value) { this.attributes[key] = value; }
  }
  function node(id) {
    if (!nodes.has(id)) nodes.set(id, new Element());
    return nodes.get(id);
  }
  function descendants(el) {
    return [el, ...el.children.flatMap(descendants)];
  }
  function textOf(el) {
    return descendants(el).map(item => item.textContent).join(" ");
  }
  const content = node("somaContent");
  const message = node("somaMessage");
  const document = { hidden: false, getElementById: node, createElement: tag => new Element(tag) };
  const context = vm.createContext({
    document, AbortController, authGeneration: 1, authenticated: true,
    window: { confirm: () => true }, DIALOGUE_INTENT_LABELS: { casual_chat: "普通闲聊" },
    IntersectionObserver: class {
      constructor(callback) { intersect = callback; }
      observe(target) { assert.equal(target, node("sec-soma")); }
    },
    element(tag, className, value = "") {
      const el = new Element(tag);
      el.className = className;
      el.textContent = value;
      return el;
    },
    setInterval: fn => { timers.add(fn); return fn; },
    clearInterval: fn => timers.delete(fn),
    adminFetch: (url, options) => new Promise(resolve => requests.push({ url, options, resolve })),
  });
  vm.runInContext(fs.readFileSync(path.join(templates, "admin-soma.js"), "utf8"), context);
  const run = code => vm.runInContext(code, context);
  const flush = () => new Promise(resolve => setImmediate(resolve));
  const normal = { status: "ok", db_ok: true };
  const policy = { policy: { mode: "shadow" }, revision: 8 };
  function snapshot(id, summary, options = {}) {
    return {
      account_id: "10001", persona_id: id,
      personas: [{ persona_id: "default", label: "默认角色" }, { persona_id: "alternate", label: "另一角色" }],
      summary, current_activity: "午休", now_ts: 1787800000, updated_at: 1787800000,
      next_activity: "休息", next_transition_at: 1787801200, timezone: "Asia/Shanghai",
      body: { energy: 60, asleep: true, levels: { energy: "适中" } }, mind: { primary_emotion: "平静" },
      rhythm_plan: { date_key: "2026-08-27", activities: [{ activity: "午休", start_minute: 780, end_minute: 810, kind: "planned" }] },
      health: normal, ...options,
    };
  }
  function take(url) {
    const request = requests.shift();
    assert.equal(request?.url, "/api/soma/" + url);
    assert.equal(request.options.headers["X-Soma-Account"], "10001");
    return request;
  }
  function resolve(request, body, status = 200) {
    request.resolve({ ok: status === 200, status, json: async () => body });
  }
  function tab(text) {
    const control = node("somaTabs").children.find(child => child.textContent === text);
    return control.listeners.click();
  }
  async function overview(id, summary, options = {}) {
    resolve(take("status" + (id ? "?persona_id=" + id : "")), snapshot(id || "default", summary, options));
    await flush();
    resolve(take("policy"), policy);
    await flush();
  }

  run("somaDashboard.syncAccount('10001')");
  assert.equal(requests.length, 0);
  intersect([{ isIntersecting: true }]);
  assert.equal(timers.size, 1);
  assert.match(message.textContent, /读取/);
  await overview("", "状态摘要甲");
  assert.match(textOf(content), /午休.*睡眠中.*平静.*状态摘要甲/);
  assert.equal(descendants(content).filter(el => el.tag === "meter").length, 16);
  assert.match(textOf(content), /精力.*60 · 适中/);

  tab("关系管理");
  resolve(take("status?persona_id=default"), snapshot("default", "状态摘要甲"));
  await flush();
  resolve(take("relations?persona_id=default&chat_type=&search=&page=1"),
    { account_id: "10001", persona_id: "default", total: 0, page: 1, page_size: 20, items: [], revision: 2 });
  await flush();
  assert.match(textOf(content), /没有符合条件的关系/);
  assert.equal(node("somaTabs").children[1].attributes["aria-selected"], "true");

  tab("状态总览");
  resolve(take("status?persona_id=default"), snapshot("default", "迟到的旧摘要"));
  await flush();
  const stalePolicy = take("policy");
  node("somaPersona").value = "alternate";
  const switched = node("somaPersona").listeners.change();
  assert.ok(stalePolicy.options.signal.aborted);
  assert.equal(content.children.length, 0);
  await overview("alternate", "当前角色摘要", { health: { status: "corrupt", corrupt_detected: true, db_ok: false } });
  await switched;
  resolve(stalePolicy, policy);
  await flush();
  assert.match(textOf(content), /当前角色摘要/);
  assert.doesNotMatch(textOf(content), /迟到的旧摘要/);
  assert.match(node("somaHealthMessage").textContent, /数据库损坏/);

  document.hidden = true;
  for (const poll of timers) poll();
  assert.equal(requests.length, 0);
  document.hidden = false;
  for (const poll of timers) poll();
  const refresh = take("status?persona_id=alternate");
  run("authGeneration += 1");
  resolve(refresh, snapshot("alternate", "过期认证摘要"));
  await flush();
  assert.equal(requests.length, 0);
  assert.doesNotMatch(textOf(content), /过期认证摘要/);

  const active = descendants(content).find(el => el.tag === "button" && el.textContent === "正式");
  active.listeners.click();
  // Active switch now requires explicit second confirmation; no immediate POST before confirming.
  assert.equal(requests.length, 0);
  const confirmActiveBtn = descendants(content).find(el => el.tag === "button" && el.textContent === "确认正式启用");
  assert.ok(confirmActiveBtn);
  confirmActiveBtn.listeners.click();
  const mode = take("mode");
  assert.deepEqual(JSON.parse(mode.options.body), { mode: "active", expected_revision: 8 });
  resolve(mode, {}, 409);
  await flush();
  assert.match(message.textContent, /版本.*刷新/);

  node("somaRefresh").listeners.click();
  resolve(take("status?persona_id=alternate"), {}, 503);
  await flush();
  assert.match(message.textContent, /读取角色状态失败/);

  node("somaRefresh").listeners.click();
  const oldAccount = take("status?persona_id=alternate");
  run("somaDashboard.syncAccount('10002')");
  assert.ok(oldAccount.options.signal.aborted);
  assert.equal(content.children.length, 0);
  const newAccount = requests.shift();
  assert.equal(newAccount.url, "/api/soma/status");
  assert.equal(newAccount.options.headers["X-Soma-Account"], "10002");
  resolve(oldAccount, snapshot("alternate", "旧账号摘要"));
  run("authenticated = false; authGeneration += 1; somaDashboard.clear()");
  assert.ok(newAccount.options.signal.aborted);
  assert.equal(timers.size, 0);
  resolve(newAccount, snapshot("default", "登出后到达"));
  await flush();
  assert.equal(content.children.length, 0);
  assert.equal(node("somaPersona").children.length, 0);
  assert.equal(requests.length, 0);
}

async function testSomaC2Enhancements() {
  const requests = [];
  const timers = new Set();
  const nodes = new Map();
  const confirmPrompts = [];
  let confirmResult = true;
  let intersect;
  class Element {
    constructor(tag = "") {
      this.tag = tag;
      this.children = [];
      this.listeners = {};
      this.attributes = {};
      this.value = "";
      this.textContent = "";
      this.checked = false;
      this.className = "";
      this.hidden = false;
      this.disabled = false;
    }
    append(...children) { this.children.push(...children); }
    replaceChildren(...children) { this.children = children; }
    addEventListener(type, listener) { this.listeners[type] = listener; }
    setAttribute(key, value) { this.attributes[key] = value; }
  }
  const node = id => {
    if (!nodes.has(id)) nodes.set(id, new Element());
    return nodes.get(id);
  };
  const descendants = el => [el, ...el.children.flatMap(descendants)];
  const textOf = el => descendants(el).map(item => item.textContent).join(" ");
  const content = node("somaContent");
  const message = node("somaMessage");
  const personaSelect = node("somaPersona");
  const context = vm.createContext({
    document: { hidden: false, activeElement: null, getElementById: node, createElement: tag => new Element(tag) },
    AbortController, authGeneration: 1, authenticated: true,
    window: { confirm: prompt => { confirmPrompts.push(prompt); return confirmResult; } },
    DIALOGUE_INTENT_LABELS: { casual_chat: "普通闲聊" },
    IntersectionObserver: class {
      constructor(callback) { intersect = callback; }
      observe(target) { assert.equal(target, node("sec-soma")); }
    },
    element(tag, className, value = "") {
      const el = new Element(tag);
      el.className = className;
      el.textContent = value;
      return el;
    },
    setInterval: fn => { timers.add(fn); return fn; },
    clearInterval: fn => timers.delete(fn),
    adminFetch: (url, options) => new Promise(resolve => requests.push({ url, options, resolve })),
  });
  vm.runInContext(fs.readFileSync(path.join(templates, "admin-soma.js"), "utf8"), context);
  const flush = () => new Promise(resolve => setImmediate(resolve));
  const run = code => vm.runInContext(code, context);
  const basePolicy = {
    mode: "active", timezone: "Asia/Shanghai", weekday_wake: "07:30", weekday_sleep: "23:30",
    weekend_wake: "09:00", weekend_sleep: "00:15", daily_jitter_minutes: 20, nap_enabled: true,
    nap_start: "13:00", nap_duration_minutes: 40, sleep_simulation_mode: "light",
    body_intensity: 0.7, emotion_sensitivity: 0.7, emotion_recovery_speed: 1, social_need_speed: 1,
    relation_speed: 1, expression_influence: 0.7, inject_enabled: true, voice_emotion_enabled: true,
    group_state_enabled: true,
  };
  const policyFixture = (revision = 12, patch = {}) => ({
    policy: { ...basePolicy, ...patch }, defaults: { ...basePolicy }, revision,
  });
  const snapshot = options => ({
    account_id: "10001", persona_id: "default", persona_label: "默认角色",
    personas: [{ persona_id: "default", label: "默认角色" }, { persona_id: "alternate", label: "另一角色" }],
    summary: "当前角色状态正常", current_activity: "工作", now_ts: 1787800000, updated_at: 1787800000,
    last_advanced_at: 1787799900, next_activity: "休息", next_transition_at: 1787801200,
    timezone: "Asia/Shanghai", mode: "shadow", effective_mode: "shadow",
    effective_scope_summary: "当前仅 1 个私聊对象正式启用，其他会话为影子模式。",
    inactive_reason: "仅影子运行", rollout: {
      scope_mode: "scoped", fallback_mode: "shadow", active_private_users: ["1001"],
      active_personas: [], active_groups: [], allowed_private_qq: ["1001", "1002"],
      allowed_group_ids: ["2001", "2002"],
    },
    health: { status: "ok", db_ok: true, code: "ok", last_error: "", last_tick_at: 1787799950,
      persona_count: 3, relation_count: 4, chat_state_count: 5, event_count: 6, pending_invalidations: 0 },
    body: { energy: 60, asleep: false, levels: {} },
    mind: { primary_emotion: "平静", intensity_label: "", levels: {} },
    rhythm_plan: { date_key: "2026-08-27", wake_minute: 450, sleep_minute: 1410, nap_enabled: false, activities: [] },
    ...options,
  });
  function take(url) {
    const req = requests.shift();
    assert.equal(req?.url, "/api/soma/" + url);
    assert.equal(req.options.headers["X-Soma-Account"], "10001");
    return req;
  }
  function resolve(req, body, status = 200) {
    req.resolve({ ok: status === 200, status, json: async () => body });
  }
  async function respondPair(statusData, policyData) {
    resolve(take("status" + (statusData.persona_id === "default" ? "?persona_id=default" : "?persona_id=" + statusData.persona_id)), statusData);
    await flush();
    resolve(take("policy"), policyData);
    await flush();
    await flush();
  }
  function tab(label) {
    const control = node("somaTabs").children.find(child => child.textContent === label);
    assert.ok(control, label);
    return control.listeners.click();
  }
  const factRow = label =>
    descendants(content).find(el => el.tag === "div" && el.children[0]?.tag === "dt" && el.children[0].textContent === label)?.children[1];

  run("somaDashboard.syncAccount('10001')");
  intersect([{ isIntersecting: true }]);
  assert.equal(requests.length, 1);
  resolve(take("status"), snapshot());
  await flush();
  resolve(take("policy"), policyFixture());
  await flush();
  await flush();

  // Overview: scope summary, inactive reason, health code/degraded reason, timestamps and counts.
  assert.match(textOf(content), /当前仅 1 个私聊对象正式启用，其他会话为影子模式。/);
  assert.match(textOf(content), /仅影子运行/);
  assert.ok(factRow("上次状态推进时间") && factRow("上次状态推进时间").textContent !== "—");
  assert.ok(factRow("后台周期检查时间") && factRow("后台周期检查时间").textContent !== "—");
  assert.match(textOf(content), /角色.*3.*关系.*4.*临时心境.*5.*事件.*6/s);

  // Clean background 15s polling still refreshes overview.
  for (const poll of [...timers]) poll();
  assert.equal(requests.length, 1);
  await respondPair(snapshot(), policyFixture());
  assert.equal(requests.length, 0);

  // Rollout form edit marks dirty, updates impact preview, and blocks background polling.
  const checkbox1002 = descendants(content).find(el => el.tag === "input" && el.type === "checkbox" && el.value === "1002");
  assert.ok(checkbox1002);
  checkbox1002.checked = true;
  checkbox1002.listeners.change();
  assert.match(textOf(content), /影响预览：配置条目：私聊 2 个/);
  for (const poll of [...timers]) poll();
  assert.equal(requests.length, 0, "dirty rollout form must block background poll");

  // 409 conflict displays explicit notice and clears dirty so subsequent refresh/switch is clean.
  const rolloutFormEl = descendants(content).find(el => el.tag === "form" && el.className === "soma-rollout-form");
  const rolloutSaving = rolloutFormEl.listeners.submit({ preventDefault() {} });
  // Expanding active private targets opens confirmation dialog before POST.
  const confirmRolloutBtn = descendants(content).find(el => el.tag === "button" && el.textContent === "确认保存范围");
  assert.ok(confirmRolloutBtn);
  const confirmedRollout = confirmRolloutBtn.listeners.click();
  const rolloutReq = take("rollout");
  assert.equal(rolloutReq.options.method, "POST");
  const rolloutBody = JSON.parse(rolloutReq.options.body);
  assert.deepEqual(rolloutBody.active_private_users.sort(), ["1001", "1002"]);
  assert.equal(rolloutBody.expected_revision, 12);
  resolve(rolloutReq, { error: "版本已变化" }, 409);
  await flush();
  await respondPair(snapshot(), policyFixture(13));
  await rolloutSaving;
  await confirmedRollout;
  assert.match(message.textContent, /版本冲突/);
  assert.match(message.textContent, /409/);
  assert.match(message.textContent, /刷新/);

  // Relations stage badge, live-decay caption, scored_count, scoped confirmations.
  const beforeRelConfirm = confirmPrompts.length;
  confirmResult = false;
  tab("关系管理");
  assert.equal(confirmPrompts.length, beforeRelConfirm, "409 already cleared dirty state");
  assert.equal(requests.length, 1);
  resolve(take("status?persona_id=default"), snapshot());
  await flush();
  resolve(take("relations?persona_id=default&chat_type=&search=&page=1"), {
    account_id: "10001", persona_id: "default", total: 1, page: 1, page_size: 20, revision: 3,
    decayed_at: 1787800001,
    items: [{ target_key: "private:1001", chat_type: "private", target_label: "关系甲", familiarity: 20,
      trust: 55, closeness: 18, comfort: 61, hurt: 2, tension: 1, last_interaction: 1787790000,
      interaction_count: 12, scored_count: 8, revision: 5, stage_code: "warming",
      stage_label: "逐渐熟悉", stage_desc: "已有多次交流，语气更放松" }],
  });
  await flush();
  assert.match(textOf(content), /逐渐熟悉/);
  assert.match(textOf(content), /已有多次交流，语气更放松/);
  assert.match(textOf(content), /数值已按当前时间实时衰减/);
  assert.match(textOf(content), /有效互动次数/);
  assert.match(textOf(content), /有效计分次数/);
  descendants(content).find(el => el.tag === "button" && el.textContent === "重置关系").listeners.click();
  assert.match(confirmPrompts.at(-1), /仅重置当前单条关系，不影响其他用户或群聊/);
  descendants(content).find(el => el.tag === "button" && el.textContent === "清空当前范围关系").listeners.click();
  assert.match(confirmPrompts.at(-1), /仅清空当前筛选范围的关系/);
  assert.equal(requests.length, 0, "cancelled confirm must not POST");

  // Rhythm form: global policy note + unsaved protection on tab switch, persona switch, refresh.
  confirmResult = true;
  tab("作息设置");
  resolve(take("status?persona_id=default"), snapshot());
  await flush();
  resolve(take("policy"), policyFixture(12));
  await flush();
  await flush();
  assert.ok(textOf(content).includes("以下为全局策略，对所有角色生效；当前角色的今日作息请见状态总览"));
  const wakeInput = descendants(content).find(el => el.tag === "input" && el.value === "07:30");
  assert.ok(wakeInput);
  wakeInput.value = "08:45";
  wakeInput.listeners.input();
  confirmResult = false;
  tab("人格参数");
  assert.match(confirmPrompts.at(-1), /未保存/);
  assert.equal(wakeInput.value, "08:45");
  assert.equal(requests.length, 0);
  personaSelect.value = "alternate";
  personaSelect.listeners.change();
  assert.match(confirmPrompts.at(-1), /切换角色|丢弃/);
  assert.equal(personaSelect.value, "default");
  assert.equal(wakeInput.value, "08:45");
  node("somaRefresh").listeners.click();
  assert.equal(requests.length, 0);
  assert.equal(wakeInput.value, "08:45");

  // Saving clears dirty; subsequent switch needs no confirmation.
  const rhythmFormEl = descendants(content).find(el => el.tag === "form" && el.className === "soma-policy");
  const savingRhythm = rhythmFormEl.listeners.submit({ preventDefault() {} });
  const savePolicyReq = take("policy");
  assert.equal(JSON.parse(savePolicyReq.options.body).policy.weekday_wake, "08:45");
  resolve(savePolicyReq, policyFixture(13, { weekday_wake: "08:45" }));
  await flush();
  await respondPair(snapshot(), policyFixture(13, { weekday_wake: "08:45" }));
  await savingRhythm;
  const beforeParamsSwitch = confirmPrompts.length;
  confirmResult = false;
  tab("人格参数");
  assert.equal(confirmPrompts.length, beforeParamsSwitch, "clean save clears dirty");
  resolve(take("status?persona_id=default"), snapshot());
  await flush();
  resolve(take("policy"), policyFixture(13, { weekday_wake: "08:45" }));
  await flush();
  assert.ok(textOf(content).includes("以下为全局策略，对所有角色生效；当前角色的今日作息请见状态总览"));
  const rangeInput = descendants(content).find(el => el.tag === "input" && el.type === "range");
  rangeInput.value = "1.1";
  rangeInput.listeners.input();
  confirmResult = true;
  tab("状态总览");
  assert.match(confirmPrompts.at(-1), /未保存/);
  await respondPair(snapshot(), policyFixture(13, { weekday_wake: "08:45" }));

  // Diagnostics: Shadow vs Active, factors labels, partial/fallback/uncertain/failed/cancelled badges.
  tab("决策诊断");
  resolve(take("status?persona_id=default"), snapshot());
  await flush();
  const baseRec = { timestamp: 1787800000, intent: "casual_chat", primary_emotion: "平静",
    chat_type: "private", delivery_result: "partial", mode: "shadow", skip_reason: "shadow",
    would_inject: true, would_use_voice_hint: "gentle", would_expression_tendency: "gentle",
    would_body_summary: "sleepy", would_relation_summary: "warming", estimated_candidate_tokens: 72,
    actual_injected: false, actual_tokens: 0, factors: "sleepy,relation_warming" };
  resolve(take("diagnostics?persona_id=default"), {
    account_id: "10001", persona_id: "default", token_measurement: "estimated",
    decisions: [
      baseRec,
      { ...baseRec, delivery_result: "fallback_text" },
      { ...baseRec, delivery_result: "uncertain" },
      { ...baseRec, delivery_result: "failed" },
      { ...baseRec, delivery_result: "cancelled", mode: "active", actual_injected: true, actual_tokens: 40, factors: "" },
    ],
  });
  await flush();
  const diagText = textOf(content);
  for (const expected of [
    "Shadow 预计生效", "Active 实际生效", "部分成功 (partial)", "已降级为文字 (fallback_text)",
    "回执不确定 (uncertain)", "发送失败 (failed)", "已取消 (cancelled)", "困倦或疲惫", "逐渐熟悉阶段关系",
    "影响因素", "72",
  ]) assert.ok(diagText.includes(expected), expected);

  run("authenticated = false");
  run("somaDashboard.clear()");
  assert.equal(timers.size, 0);
}

async function testSomaPrelaunchAuditUI() {
  const requests = [];
  const timers = new Set();
  const nodes = new Map();
  let intersect;
  class Element {
    constructor(tag = "") {
      this.tag = tag; this.children = []; this.listeners = {}; this.attributes = {};
      this.value = ""; this.textContent = ""; this.checked = false; this.className = "";
      this.hidden = false; this.disabled = false; this.parentNode = null;
    }
    append(...children) { for (const c of children) { if (c && typeof c === "object") c.parentNode = this; this.children.push(c); } }
    prepend(...children) { for (const c of children) { if (c && typeof c === "object") c.parentNode = this; } this.children.unshift(...children); }
    removeChild(child) { const i = this.children.indexOf(child); if (i >= 0) { this.children.splice(i, 1); child.parentNode = null; } }
    replaceChildren(...children) { this.children = []; this.append(...children); }
    addEventListener(type, listener) { this.listeners[type] = listener; }
    setAttribute(name, value) { this.attributes[name] = value; }
    focus() {}
    contains() { return false; }
  }
  const node = id => { if (!nodes.has(id)) nodes.set(id, new Element("div")); return nodes.get(id); };
  const content = node("somaContent");
  const message = node("somaMessage");
  const document = {
    hidden: false, activeElement: null,
    getElementById: node, createElement: tag => new Element(tag), querySelector: () => null,
  };
  const descendants = el => el.children.flatMap(child => [child, ...descendants(child)]);
  const textOf = el => [el.textContent, ...el.children.map(textOf)].filter(Boolean).join(" ");
  const context = vm.createContext({
    document,
    window: { confirm: () => false },
    Intl, Date, Math, Number, String, Boolean, Array, Object, Set, Map, JSON, Error, RegExp, Promise,
    encodeURIComponent, AbortController,
    IntersectionObserver: function (cb) { intersect = cb; return { observe() {} }; },
    DIALOGUE_INTENT_LABELS: { casual_chat: "普通闲聊" },
    authGeneration: 1, authenticated: true,
    element: (tag, cls, text) => { const el = new Element(tag); if (cls) el.className = cls; if (text !== undefined) el.textContent = text; return el; },
    setInterval: fn => { timers.add(fn); return fn; },
    clearInterval: fn => timers.delete(fn),
    adminFetch: (url, options) => new Promise(resolve => requests.push({ url, options, resolve })),
  });
  vm.runInContext(fs.readFileSync(path.join(templates, "admin-soma.js"), "utf8"), context);
  const run = code => vm.runInContext(code, context);
  const flush = () => new Promise(resolve => setImmediate(resolve));
  const take = url => { const r = requests.shift(); assert.equal(r?.url, "/api/soma/" + url); return r; };
  const resolve = (r, body, status = 200) => r.resolve({ ok: status === 200, status, json: async () => body });

  const makeStatus = (overrides = {}) => ({
    account_id: "10001", persona_id: "default", persona_label: "默认角色",
    personas: [{ persona_id: "default", label: "默认角色" }],
    summary: "状态正常", current_activity: "工作", now_ts: 1787800000, updated_at: 1787800000,
    last_advanced_at: 1787800000, next_activity: "午饭", next_transition_at: 1787803600,
    timezone: "Asia/Shanghai", mode: "shadow", effective_mode: "per_session",
    effective_scope_summary: "全局为影子模式，当前账号按配置条目对 1 个私聊对象 正式启用，其他会话为影子模式。",
    has_active_targets: true, rollout_invalid: false, rollout_error_reason: "", rollout_revision: 5,
    scope_info: {
      global_mode: "shadow", account_scope_mode: "scoped", current_persona_mode: "per_session",
      current_persona_mode_label: "按会话生效", active_private_count: 1, active_group_count: 0,
      configured_group_count: 0, active_persona_count: 0, has_active_targets: true,
      fallback_mode: "shadow", group_state_enabled: true, rollout_invalid: false,
      rollout_error_reason: "", summary: "全局为影子模式，当前账号按配置条目对 1 个私聊对象 正式启用，其他会话为影子模式。",
      quick_off_hint: "当前存在正式启用对象，切换到关闭模式可停止全部 Soma 状态注入。",
    },
    rollout: {
      scope_mode: "scoped", fallback_mode: "shadow", active_private_users: ["20001"],
      active_personas: [], active_groups: [], allowed_private_qq: ["20001", "20002"], allowed_group_ids: ["80001"],
    },
    body: { energy: 70, asleep: false, levels: { energy: "偏高" } },
    mind: { primary_emotion: "平静" },
    rhythm_plan: { date_key: "2026-12-25", activities: [] },
    health: { status: "ok", db_ok: true, code: "ok" },
    ...overrides,
  });
  const makePolicy = (mode = "shadow", rev = 5, extra = {}) => ({
    policy: { mode, timezone: "Asia/Shanghai", weekday_wake: "07:30", weekday_sleep: "23:30",
      weekend_wake: "09:00", weekend_sleep: "00:15", daily_jitter_minutes: 20, nap_enabled: true,
      nap_start: "13:00", nap_duration_minutes: 40, sleep_simulation_mode: "light",
      body_intensity: 0.7, emotion_sensitivity: 0.7, emotion_recovery_speed: 1, social_need_speed: 1,
      relation_speed: 1, expression_influence: 0.7, inject_enabled: true, voice_emotion_enabled: true,
      group_state_enabled: true, ...extra },
    revision: rev,
  });

  run("somaDashboard.syncAccount('10001')");
  intersect([{ isIntersecting: true }]);
  resolve(take("status"), makeStatus());
  await flush();
  resolve(take("policy"), makePolicy("shadow", 5));
  await flush();

  // 1) Shadow active targets clearly shown + quick-off button present.
  const overviewText = textOf(content);
  assert.match(overviewText, /按会话生效/);
  assert.match(overviewText, /私聊 1 个/);
  assert.match(overviewText, /切换到关闭模式可停止全部 Soma 状态注入/);
  assert.ok(descendants(content).find(el => el.tag === "button" && el.textContent === "全部关闭（Off）"));

  // 2) Active confirmation: cancel sends ZERO requests.
  const activeBtn = descendants(content).find(el => el.tag === "button" && el.textContent === "正式");
  activeBtn.listeners.click();
  assert.equal(requests.length, 0);
  const dialog = descendants(content).find(el => el.className === "soma-confirm-dialog");
  assert.ok(dialog);
  assert.match(textOf(dialog), /全局运行模式设置/);
  descendants(dialog).find(el => el.tag === "button" && el.textContent === "取消").listeners.click();
  assert.equal(requests.length, 0);

  // 3) Active confirmation: double-clicking confirm sends ONLY ONE POST.
  activeBtn.listeners.click();
  const dialog2 = descendants(content).find(el => el.className === "soma-confirm-dialog");
  const okBtn = descendants(dialog2).find(el => el.tag === "button" && el.textContent === "确认正式启用");
  okBtn.listeners.click();
  okBtn.listeners.click();
  assert.equal(requests.length, 1);
  const modePost = take("mode");
  assert.deepEqual(JSON.parse(modePost.options.body), { mode: "active", expected_revision: 5 });
  resolve(modePost, { mode: "active", revision: 6 });
  await flush();
  resolve(take("status?persona_id=default"), makeStatus({
    mode: "active", rollout_revision: 6,
    scope_info: { ...makeStatus().scope_info, global_mode: "active" },
  }));
  await flush();
  resolve(take("policy"), makePolicy("active", 6));
  await flush();

  // 4) scoped -> global expansion triggers confirmation; account switch invalidates open confirmation.
  const scopeSelect = descendants(content).find(el => el.tag === "select" && el.value === "scoped");
  assert.ok(scopeSelect);
  scopeSelect.value = "global";
  scopeSelect.listeners.change();
  assert.match(textOf(content), /当前账号所有会话将正式启用/);
  // Revert back to original value -> normalized dirty returns to false so poll resumes!
  scopeSelect.value = "scoped";
  scopeSelect.listeners.change();
  for (const poll of [...timers]) poll();
  assert.equal(requests.length, 1, "reverted value clears normalized dirty and allows background poll");
  resolve(take("status?persona_id=default"), makeStatus({
    mode: "active", rollout_revision: 6,
    scope_info: { ...makeStatus().scope_info, global_mode: "active" },
  }));
  await flush();
  resolve(take("policy"), makePolicy("active", 6));
  await flush();

  // Re-select global and submit -> confirm dialog opens; switching account invalidates it!
  const scopeSelect2 = descendants(content).find(el => el.tag === "select" && el.value === "scoped");
  scopeSelect2.value = "global";
  scopeSelect2.listeners.change();
  descendants(content).find(el => el.tag === "form" && el.className === "soma-rollout-form").listeners.submit({ preventDefault() {} });
  const expandDialog = descendants(content).find(el => el.className === "soma-confirm-dialog");
  assert.ok(expandDialog);
  assert.match(textOf(expandDialog), /从“指定范围灰度”切换为“全局模式”/);
  const staleConfirmBtn = descendants(expandDialog).find(el => el.tag === "button" && el.textContent === "确认保存范围");
  run("somaDashboard.syncAccount('10002')");
  const acct2Req = requests.shift();
  assert.equal(acct2Req.options.headers["X-Soma-Account"], "10002");
  staleConfirmBtn.listeners.click();
  assert.equal(requests.length, 0, "account switch must invalidate stale confirmation button");

  // 5) Corrupt rollout diagnostic banner rendered clearly.
  resolve(acct2Req, makeStatus({
    account_id: "10002", rollout_invalid: true, rollout_error_reason: "invalid_account_config",
    has_active_targets: false, inactive_reason: "灰度配置异常，已安全降级为影子模式",
    scope_info: { ...makeStatus().scope_info, account_scope_mode: "corrupt", rollout_invalid: true,
      rollout_error_reason: "invalid_account_config", has_active_targets: false, current_persona_mode: "shadow",
      current_persona_mode_label: "异常降级（影子）" },
  }));
  await flush();
  resolve(take("policy"), makePolicy("active", 7));
  await flush();
  assert.match(textOf(content), /灰度配置异常/);

  // 6) Logout clears timers and state cleanly.
  run("authenticated = false; authGeneration += 1; somaDashboard.clear()");
  assert.equal(timers.size, 0);
  assert.equal(content.children.length, 0);
}

// An unresolved mock request must fail CI even if Node has no remaining event handles.
process.exitCode = 1;
Promise.resolve()
  .then(() => testAuthenticationLifecycle())
  .then(() => testRailScrollSpy())
  .then(() => testAgyModelHotSwitchAndCircuit())
  .then(() => testPhase3MultiBubbleAndLongMemoryCategories())
  .then(() => testPhase4MediaToolsAndGroupPolicies())
  .then(() => testPhase5DialoguePolicyAndRailAffordance())
  .then(() => testMobileNavReclickHistoryAndReducedMotion())
  .then(() => testHiddenPollGatingAndVisibilityRefresh())
  .then(() => testOpsLoggingAndCostEstimationUI())
  .then(() => testSomaDashboard())
  .then(() => testSomaC2Enhancements())
  .then(() => testSomaPrelaunchAuditUI())
  .then(() => {
    process.exitCode = 0;
    console.log("Admin JavaScript tests passed");
  })
  .catch(error => console.error(error));
