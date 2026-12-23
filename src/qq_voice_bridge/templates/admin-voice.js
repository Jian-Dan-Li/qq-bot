const voiceOpsMetrics = document.getElementById("voiceOpsMetrics");
const voiceFailureReasons = document.getElementById("voiceFailureReasons");
const voiceOpsMsg = document.getElementById("voiceOpsMsg");
const voiceOpsBadge = document.getElementById("voiceOpsBadge");
const voicePolicyDetails = document.getElementById("voicePolicyDetails");
const voicePolicyFields = document.getElementById("voicePolicyFields");
const voicePolicyForm = document.getElementById("voicePolicyForm");
const voiceRefreshBtn = document.getElementById("voiceRefreshBtn");
const voiceHealthBtn = document.getElementById("voiceHealthBtn");
const voiceWarmupBtn = document.getElementById("voiceWarmupBtn");
const voiceResetCircuitBtn = document.getElementById("voiceResetCircuitBtn");
const voiceCleanupTempBtn = document.getElementById("voiceCleanupTempBtn");
const voicePolicySaveBtn = document.getElementById("voicePolicySaveBtn");
const voiceTempMaxMiBInput = document.getElementById("voiceTempMaxMiB");

const VOICE_POLICY_FIELDS = [
  { key: "max_concurrency", editKey: "max_concurrency", id: "voiceMaxConcurrency", kind: "int", min: 1, max: 16, label: "最大并发" },
  { key: "max_queue", editKey: "max_queue", id: "voiceMaxQueue", kind: "int", min: 0, max: 64, label: "最大排队" },
  { key: "timeout_sec", editKey: "timeout_sec", id: "voiceTimeoutSec", kind: "float", min: 0, exclusiveMin: true, max: 1000000000, label: "超时" },
  { key: "circuit_failure_threshold", editKey: "circuit_failure_threshold", id: "voiceCircuitFailureThreshold", kind: "int", min: 1, max: 100, label: "熔断阈值" },
  { key: "circuit_cooldown_sec", editKey: "circuit_cooldown_sec", id: "voiceCircuitCooldownSec", kind: "float", min: 0, max: 86400, label: "熔断冷却" },
  { key: "fallback_to_text", editKey: "fallback_to_text", id: "voiceFallbackToText", kind: "bool" },
  { key: "warmup_enabled", editKey: "warmup_enabled", id: "voiceWarmupEnabled", kind: "bool" },
  { key: "smart_strategy_enabled", editKey: "smart_strategy_enabled", id: "voiceSmartStrategyEnabled", kind: "bool" },
  { key: "private.max_chars", editKey: "private.max_chars", id: "voicePrivateMaxChars", kind: "int", min: 1, max: 5000, label: "私聊最大字数" },
  { key: "private.cooldown_sec", editKey: "private.cooldown_sec", id: "voicePrivateCooldownSec", kind: "float", min: 0, max: 3600, label: "私聊冷却" },
  { key: "private.max_per_window", editKey: "private.max_per_window", id: "voicePrivateMaxPerWindow", kind: "int", min: 1, max: 100, label: "私聊窗口上限" },
  { key: "private.window_sec", editKey: "private.window_sec", id: "voicePrivateWindowSec", kind: "float", min: 1, max: 3600, label: "私聊窗口时长" },
  { key: "private.max_consecutive", editKey: "private.max_consecutive", id: "voicePrivateMaxConsecutive", kind: "int", min: 1, max: 100, label: "私聊最大连续" },
  { key: "private.skip_code_formula_url", editKey: "private.skip_code_formula_url", id: "voicePrivateSkipCodeFormulaUrl", kind: "bool" },
  { key: "group.max_chars", editKey: "group.max_chars", id: "voiceGroupMaxChars", kind: "int", min: 1, max: 5000, label: "群聊最大字数" },
  { key: "group.cooldown_sec", editKey: "group.cooldown_sec", id: "voiceGroupCooldownSec", kind: "float", min: 0, max: 3600, label: "群聊冷却" },
  { key: "group.max_per_window", editKey: "group.max_per_window", id: "voiceGroupMaxPerWindow", kind: "int", min: 1, max: 100, label: "群聊窗口上限" },
  { key: "group.window_sec", editKey: "group.window_sec", id: "voiceGroupWindowSec", kind: "float", min: 1, max: 3600, label: "群聊窗口时长" },
  { key: "group.max_consecutive", editKey: "group.max_consecutive", id: "voiceGroupMaxConsecutive", kind: "int", min: 1, max: 100, label: "群聊最大连续" },
  { key: "group.skip_code_formula_url", editKey: "group.skip_code_formula_url", id: "voiceGroupSkipCodeFormulaUrl", kind: "bool" },
];

const VOICE_TEMP_FIELDS = [
  { key: "ttl_sec", editKey: "temp.ttl_sec", id: "voiceTempTtlSec", kind: "int", min: 1, max: 604800, label: "临时文件保留时长" },
  { key: "cleanup_interval_sec", editKey: "temp.cleanup_interval_sec", id: "voiceTempCleanupIntervalSec", kind: "int", min: 30, max: 86400, label: "临时文件清理间隔" },
];

const VOICE_FAILURE_LABELS = {
  timeout: "超时",
  connection: "连接失败",
  http_error: "上游 HTTP 错误",
  invalid_wav: "音频格式无效",
  silent_audio: "静音音频",
  empty_text: "空文本",
  queue_full: "队列已满",
  circuit_open: "熔断拦截",
};

const voicePolicyInputs = new Map();
for (const entry of [...VOICE_POLICY_FIELDS, ...VOICE_TEMP_FIELDS]) {
  voicePolicyInputs.set(entry.id, document.getElementById(entry.id));
}

const voiceMediaControllers = new Set();
let voiceRefreshRequest = null;
let voiceActionPending = false;
let voicePolicyPending = false;
let voicePolicyLoaded = false;
const voicePolicyEdits = new Set();

function voiceNumber(value) {
  const number = Number(value);
  return Number.isFinite(number) ? number : 0;
}

function formatVoiceNumber(value) {
  return voiceNumber(value).toLocaleString("zh-CN");
}

function formatVoicePercent(value) {
  const ratio = Math.min(1, Math.max(0, voiceNumber(value)));
  return (ratio * 100).toFixed(1) + "%";
}

function formatVoiceBytes(value) {
  const bytes = voiceNumber(value);
  if (bytes <= 0) return "0 B";
  if (bytes < 1024) return Math.round(bytes) + " B";
  if (bytes < 1024 * 1024) return (bytes / 1024).toFixed(1) + " KiB";
  if (bytes < 1024 * 1024 * 1024) return (bytes / 1024 / 1024).toFixed(1) + " MiB";
  return (bytes / 1024 / 1024 / 1024).toFixed(2) + " GiB";
}

function formatVoiceMiB(bytes) {
  const value = voiceNumber(bytes);
  if (value <= 0) return "";
  return String(value / (1024 * 1024));
}

function voiceStatusLabel(status) {
  const labels = {
    ready: "就绪",
    degraded: "降级",
    circuit_open: "熔断中",
    unknown: "未知",
    unavailable: "未接入",
  };
  return labels[status] || status || "未知";
}

function voiceCircuitLabel(tts) {
  const state = String(tts.circuit_state || "closed");
  if (state === "open") {
    const cooldown = Math.ceil(voiceNumber(tts.remaining_cooldown_sec));
    return cooldown > 0 ? `熔断中（剩 ${cooldown} 秒）` : "熔断中";
  }
  if (state === "half_open") return "半开探测";
  if (state === "closed") return "正常";
  return state || "未知";
}

function voicePolicyNestedValue(policy, key) {
  const parts = key.split(".");
  let current = policy;
  for (const part of parts) {
    if (!current || typeof current !== "object") return undefined;
    current = current[part];
  }
  return current;
}

function setVoicePolicyNested(target, key, value) {
  const parts = key.split(".");
  if (parts.length === 1) {
    target[key] = value;
    return;
  }
  const scope = parts[0];
  if (!target[scope] || typeof target[scope] !== "object") target[scope] = {};
  target[scope][parts[1]] = value;
}

function updateVoiceMediaControls() {
  const busy = Boolean(voiceRefreshRequest) || voiceActionPending || voicePolicyPending;
  const disabled = !authenticated || busy;
  for (const button of [voiceRefreshBtn, voiceHealthBtn, voiceWarmupBtn, voiceResetCircuitBtn, voiceCleanupTempBtn]) {
    button.disabled = disabled;
  }
  const policyDisabled = !authenticated || busy || !voicePolicyLoaded;
  if (voicePolicyFields) voicePolicyFields.disabled = policyDisabled;
  voicePolicySaveBtn.disabled = policyDisabled;
  for (const entry of [...VOICE_POLICY_FIELDS, ...VOICE_TEMP_FIELDS]) {
    const input = voicePolicyInputs.get(entry.id);
    if (input) input.disabled = policyDisabled;
  }
  voiceTempMaxMiBInput.disabled = policyDisabled;
}

function showVoiceOpsMessage(text, type = "") {
  voiceOpsMsg.className = type ? "msg " + type : "msg";
  voiceOpsMsg.textContent = text;
}

function renderVoiceOpsBadge(tts) {
  const status = String(tts.service_status || tts.status || "unavailable");
  const classes = {
    ready: ["badge badge-ok", "就绪"],
    degraded: ["badge badge-warn", "降级"],
    circuit_open: ["badge badge-err", "熔断中"],
    unknown: ["badge", "未知"],
    unavailable: ["badge badge-warn", "未接入"],
  };
  const [className, label] = classes[status] || ["badge", voiceStatusLabel(status)];
  voiceOpsBadge.className = className;
  voiceOpsBadge.textContent = label;
}

function renderVoiceOpsMetrics(tts, tempFiles) {
  const ttsData = tts && typeof tts === "object" ? tts : {};
  const tempData = tempFiles && typeof tempFiles === "object" ? tempFiles : {};
  const total = voiceNumber(ttsData.total);
  const maxBytes = voiceNumber(tempData.max_bytes);
  const disk = maxBytes > 0
    ? `${formatVoiceBytes(tempData.total_bytes)} / ${formatVoiceBytes(maxBytes)}`
    : formatVoiceBytes(tempData.total_bytes);
  const entries = [
    ["服务状态", voiceStatusLabel(String(ttsData.service_status || ttsData.status || "unavailable"))],
    ["请求次数", `${formatVoiceNumber(total)} 次`],
    ["成功率", formatVoicePercent(ttsData.success_rate)],
    ["平均延迟", `${formatVoiceNumber(Math.round(voiceNumber(ttsData.avg_latency_ms)))} ms`],
    ["运行/排队", `${formatVoiceNumber(ttsData.in_flight)} / ${formatVoiceNumber(ttsData.queued)}`],
    ["熔断状态", voiceCircuitLabel(ttsData)],
    ["临时文件数", `${formatVoiceNumber(tempData.file_count)} 个`],
    ["磁盘占用", disk],
  ];
  voiceOpsMetrics.replaceChildren(...entries.map(([label, value]) => {
    const item = element("div", "voice-ops-metric");
    item.append(element("dt", "meta", label), element("dd", "", value));
    return item;
  }));
}

function renderVoiceFailures(tts) {
  const reasons = tts && typeof tts === "object" && tts.failure_reasons && typeof tts.failure_reasons === "object"
    ? tts.failure_reasons : {};
  const items = Object.entries(reasons)
    .filter(([, count]) => voiceNumber(count) > 0)
    .map(([reason, count]) => element(
      "li", "", `${VOICE_FAILURE_LABELS[reason] || reason} · ${formatVoiceNumber(count)} 次`,
    ));
  voiceFailureReasons.replaceChildren(...(items.length ? items : [element("li", "meta", "暂无失败记录")]));
}

function renderVoicePolicy(voicePolicy, tempPolicy, force = false) {
  const voice = voicePolicy && typeof voicePolicy === "object" ? voicePolicy : {};
  const temp = tempPolicy && typeof tempPolicy === "object" ? tempPolicy : {};
  for (const entry of VOICE_POLICY_FIELDS) {
    if (!force && voicePolicyEdits.has(entry.editKey)) continue;
    const input = voicePolicyInputs.get(entry.id);
    const value = voicePolicyNestedValue(voice, entry.key);
    if (entry.kind === "bool") input.checked = Boolean(value);
    else input.value = value === undefined || value === null ? "" : String(value);
  }
  for (const entry of VOICE_TEMP_FIELDS) {
    if (!force && voicePolicyEdits.has(entry.editKey)) continue;
    const input = voicePolicyInputs.get(entry.id);
    const value = temp[entry.key];
    input.value = value === undefined || value === null ? "" : String(value);
  }
  if (force || !voicePolicyEdits.has("temp.max_bytes")) {
    voiceTempMaxMiBInput.value = formatVoiceMiB(temp.max_bytes);
  }
}

function renderVoiceMediaStatus(data, forcePolicy = false) {
  const payload = data && typeof data === "object" ? data : {};
  const tts = payload.tts && typeof payload.tts === "object" ? payload.tts : {};
  const tempFiles = payload.temp_files && typeof payload.temp_files === "object" ? payload.temp_files : {};
  renderVoiceOpsMetrics(tts, tempFiles);
  renderVoiceFailures(tts);
  renderVoicePolicy(payload.voice_policy || {}, payload.temp_policy || {}, forcePolicy);
  renderVoiceOpsBadge(tts);
  voicePolicyLoaded = true;
  updateVoiceMediaControls();
}

function startVoiceMediaRequest() {
  const generation = authGeneration;
  const controller = new AbortController();
  voiceMediaControllers.add(controller);
  return {
    generation,
    controller,
    current: () => generation === authGeneration
      && voiceMediaControllers.has(controller) && !controller.signal.aborted,
    done: () => voiceMediaControllers.delete(controller),
  };
}

async function refreshVoiceMediaStatus({ notify = false, forcePolicy = false } = {}) {
  if (!authenticated || voiceActionPending || voicePolicyPending) return;
  const generation = authGeneration;
  voiceRefreshRequest?.abort();
  const controller = new AbortController();
  voiceRefreshRequest = controller;
  voiceMediaControllers.add(controller);
  const current = () => generation === authGeneration
    && voiceRefreshRequest === controller && !controller.signal.aborted;
  if (notify) showVoiceOpsMessage("正在刷新语音服务监控…");
  updateVoiceMediaControls();
  try {
    const res = await adminFetch("/api/voice-media/status", { signal: controller.signal });
    if (!current()) return;
    if (res.status === 401 || res.status === 403) return;
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const data = await res.json();
    if (!current()) return;
    renderVoiceMediaStatus(data, forcePolicy);
    if (notify) showVoiceOpsMessage("语音服务监控已刷新。", "ok");
  } catch (error) {
    if (!current() || error.name === "AbortError") return;
    showVoiceOpsMessage("暂时无法获取语音服务监控，请稍后重试。", "err");
  } finally {
    voiceMediaControllers.delete(controller);
    if (voiceRefreshRequest === controller) voiceRefreshRequest = null;
    if (generation === authGeneration) updateVoiceMediaControls();
  }
}

function voiceActionPendingText(action) {
  return {
    reset_circuit: "正在复位 TTS 熔断状态…",
    check_health: "正在检查语音服务健康状态…",
    warmup: "正在预热语音服务…",
    cleanup_temp: "正在清理临时文件…",
  }[action] || "正在执行语音服务操作…";
}

async function runVoiceMediaAction(action) {
  if (!authenticated || voiceActionPending) return;
  const request = startVoiceMediaRequest();
  voiceActionPending = true;
  updateVoiceMediaControls();
  showVoiceOpsMessage(voiceActionPendingText(action));
  try {
    const res = await adminFetch("/api/voice-media/actions", {
      method: "POST",
      signal: request.controller.signal,
      body: JSON.stringify({ action }),
    });
    if (!request.current()) return;
    const body = await res.json();
    if (!request.current()) return;
    if (!res.ok) {
      showVoiceOpsMessage(`操作失败：${body.error || "请稍后重试。"}`, "err");
      return;
    }
    if (body.status) renderVoiceMediaStatus(body.status, false);
    showVoiceOpsMessage(body.detail || "操作已完成。", body.ok === false ? "err" : "ok");
  } catch (error) {
    if (!request.current() || error.name === "AbortError") return;
    showVoiceOpsMessage("操作失败，请重试。", "err");
  } finally {
    request.done();
    if (request.generation === authGeneration) {
      voiceActionPending = false;
      updateVoiceMediaControls();
    }
  }
}

function readVoiceNumberInput(input, entry) {
  if (input.validity?.valid === false) {
    input.reportValidity?.();
    throw new Error(`${entry.label}设置无效。`);
  }
  const raw = String(input.value ?? "").trim();
  if (!raw) throw new Error(`${entry.label}不能为空。`);
  const value = Number(raw);
  if (!Number.isFinite(value)) throw new Error(`${entry.label}需为有效数字。`);
  if (entry.kind === "int" && !Number.isInteger(value)) throw new Error(`${entry.label}需为整数。`);
  if (entry.exclusiveMin ? value <= entry.min : value < entry.min) {
    throw new Error(`${entry.label}超出允许范围。`);
  }
  if (entry.max !== undefined && value > entry.max) throw new Error(`${entry.label}超出允许范围。`);
  return value;
}

function readVoiceTempMaxBytes() {
  const input = voiceTempMaxMiBInput;
  if (input.validity?.valid === false) {
    input.reportValidity?.();
    throw new Error("临时文件磁盘上限设置无效。");
  }
  const raw = String(input.value ?? "").trim();
  if (!raw) throw new Error("临时文件磁盘上限不能为空。");
  const mib = Number(raw);
  if (!Number.isFinite(mib) || mib <= 0) throw new Error("临时文件磁盘上限需为正数。");
  const bytes = Math.round(mib * 1024 * 1024);
  if (bytes < 1048576 || bytes > 10737418240) {
    throw new Error("临时文件磁盘上限需在 1 到 10240 MiB 之间。");
  }
  return bytes;
}

function collectVoiceMediaPolicy() {
  const voicePolicy = {};
  for (const entry of VOICE_POLICY_FIELDS) {
    const input = voicePolicyInputs.get(entry.id);
    if (entry.kind === "bool") {
      setVoicePolicyNested(voicePolicy, entry.key, Boolean(input.checked));
    } else {
      setVoicePolicyNested(voicePolicy, entry.key, readVoiceNumberInput(input, entry));
    }
  }
  const tempPolicy = {};
  for (const entry of VOICE_TEMP_FIELDS) {
    const input = voicePolicyInputs.get(entry.id);
    tempPolicy[entry.key] = readVoiceNumberInput(input, entry);
  }
  tempPolicy.max_bytes = readVoiceTempMaxBytes();
  return { voice_policy: voicePolicy, temp_policy: tempPolicy };
}

async function saveVoiceMediaPolicy(event) {
  event?.preventDefault?.();
  if (!authenticated || voicePolicyPending || !voicePolicyLoaded) return;
  let payload;
  try {
    payload = collectVoiceMediaPolicy();
  } catch (error) {
    showVoiceOpsMessage(error.message, "err");
    return;
  }
  const request = startVoiceMediaRequest();
  voicePolicyPending = true;
  updateVoiceMediaControls();
  showVoiceOpsMessage("正在保存语音与临时文件策略…");
  try {
    const res = await adminFetch("/api/voice-media/policy", {
      method: "POST",
      signal: request.controller.signal,
      body: JSON.stringify(payload),
    });
    if (!request.current()) return;
    const body = await res.json();
    if (!request.current()) return;
    if (!res.ok) {
      showVoiceOpsMessage(`保存失败：${body.error || "请稍后重试。"}`, "err");
      return;
    }
    voicePolicyEdits.clear();
    renderVoicePolicy(body.voice_policy || {}, body.temp_policy || {}, true);
    voicePolicyLoaded = true;
    showVoiceOpsMessage("语音与临时文件策略已保存并立即生效。", "ok");
  } catch (error) {
    if (!request.current() || error.name === "AbortError") return;
    showVoiceOpsMessage("保存失败，请重试。", "err");
  } finally {
    request.done();
    if (request.generation === authGeneration) {
      voicePolicyPending = false;
      updateVoiceMediaControls();
    }
  }
}

function clearVoiceMediaUI() {
  for (const controller of voiceMediaControllers) {
    try {
      controller.abort();
    } catch {
      // Ignore already-aborted controllers.
    }
  }
  voiceMediaControllers.clear();
  voiceRefreshRequest = null;
  voiceActionPending = false;
  voicePolicyPending = false;
  voicePolicyLoaded = false;
  voicePolicyEdits.clear();
  voicePolicyDetails.open = false;
  voiceOpsMetrics.replaceChildren();
  voiceFailureReasons.replaceChildren();
  voiceOpsMsg.className = "msg";
  voiceOpsMsg.textContent = "";
  voiceOpsBadge.className = "badge";
  voiceOpsBadge.textContent = "等待数据";
  for (const entry of [...VOICE_POLICY_FIELDS, ...VOICE_TEMP_FIELDS]) {
    const input = voicePolicyInputs.get(entry.id);
    if (entry.kind === "bool") input.checked = false;
    else input.value = "";
  }
  voiceTempMaxMiBInput.value = "";
  updateVoiceMediaControls();
}

for (const entry of [...VOICE_POLICY_FIELDS, ...VOICE_TEMP_FIELDS]) {
  const input = voicePolicyInputs.get(entry.id);
  const markEdited = () => voicePolicyEdits.add(entry.editKey);
  input.addEventListener("input", markEdited);
  input.addEventListener("change", markEdited);
}
voiceTempMaxMiBInput.addEventListener("input", () => voicePolicyEdits.add("temp.max_bytes"));
voiceTempMaxMiBInput.addEventListener("change", () => voicePolicyEdits.add("temp.max_bytes"));

voiceRefreshBtn.addEventListener("click", () => refreshVoiceMediaStatus({ notify: true }));
voiceHealthBtn.addEventListener("click", () => runVoiceMediaAction("check_health"));
voiceWarmupBtn.addEventListener("click", () => runVoiceMediaAction("warmup"));
voiceResetCircuitBtn.addEventListener("click", () => runVoiceMediaAction("reset_circuit"));
voiceCleanupTempBtn.addEventListener("click", () => runVoiceMediaAction("cleanup_temp"));
voicePolicyForm.addEventListener("submit", saveVoiceMediaPolicy);

updateVoiceMediaControls();
