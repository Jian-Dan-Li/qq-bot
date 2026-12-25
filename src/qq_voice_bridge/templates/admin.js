let displayedAccountId = null;
let lastSavedMode = "text";
let lastSavedMultiBubble = false;
let personaDirty = false;
let selectedStickerFilter = "all";
let lastStickerSummary = null;
let lastStickerKey = "";
let authenticated = false;
let rejectedToken = null;
let statusRequest = null;
let memoryRequest = null;
let tokenTimer;
let pollTimer = null;
let authGeneration = 0;
let authController = new AbortController();
let previewRequest = null;
let previewObserver = null;
const previewURLs = new Set();

const ICON_PATHS = {
  radio: "M5 16a10 10 0 0 1 0-8m14 0a10 10 0 0 1 0 8M8 14a5 5 0 0 1 0-4m8 0a5 5 0 0 1 0 4m-2-2a2 2 0 1 1-4 0 2 2 0 0 1 4 0Z",
  activity: "M2 12h5l3-8 4 16 3-8h5",
  "sliders-horizontal": "M3 6h7m4 0h7M3 12h11m4 0h3M3 18h3m4 0h11M10 4v4m8 2v4M6 16v4",
  sparkles: "m10 2 2.5 6.5L19 11l-6.5 2.5L10 20l-2.5-6.5L1 11l6.5-2.5L10 2Zm9 12v6m-3-3h6m-2-15v4m-2-2h4",
  smile: "M22 12a10 10 0 1 1-20 0 10 10 0 0 1 20 0ZM8 14c2 3 6 3 8 0M9 9h.01M15 9h.01",
  database: "M21 5c0 2-4 3-9 3S3 7 3 5s4-3 9-3 9 1 9 3ZM3 5v14c0 2 4 3 9 3s9-1 9-3V5M3 12c0 2 4 3 9 3s9-1 9-3",
  "key-round": "M15 3a6 6 0 0 0-5.6 8.2L2 18.6V22h4v-3h3v-3l2.8-2.4A6 6 0 1 0 15 3Zm2 4h.01",
  "refresh-cw": "M20 7a9 9 0 0 0-15-2L2 8m0-5v5h5m-3 9a9 9 0 0 0 15 2l3-3m0 5v-5h-5",
  wifi: "M2 8a16 16 0 0 1 20 0M5 12a11 11 0 0 1 14 0m-11 4a6 6 0 0 1 8 0m-4 4h.01",
  "user-check": "M13 21H3v-2a4 4 0 0 1 4-4h4m2-7a4 4 0 1 1-8 0 4 4 0 0 1 8 0Zm2 7 2 2 5-5",
  cpu: "M6 6h12v12H6zm3 3h6v6H9zM9 3v3m6-3v3M9 18v3m6-3v3M3 9h3m-3 6h3m12-6h3m-3 6h3",
  layers: "m12 2 10 5-10 5L2 7l10-5ZM2 12l10 5 10-5M2 17l10 5 10-5",
  check: "m5 12 4 4L19 6",
  upload: "M3 15v5a1 1 0 0 0 1 1h16a1 1 0 0 0 1-1v-5M12 16V3m-5 5 5-5 5 5",
  "message-square": "M21 4v13H8l-5 4V4h18Z",
  send: "m22 2-7 20-4-9-9-4L22 2ZM22 2 11 13",
  "trash-2": "M3 6h18M8 6V3h8v3m3 0-1 15H6L5 6m5 4v7m4-7v7",
  clock: "M22 12a10 10 0 1 1-20 0 10 10 0 0 1 20 0ZM12 6v6l4 2",
  "alert-circle": "M22 12a10 10 0 1 1-20 0 10 10 0 0 1 20 0ZM12 8v5m0 3h.01",
  minus: "M5 12h14",
};

const MODE_LABELS = {
  text: "仅文字 (text)",
  text_mostly: "文字为主·偶尔语音 (text_mostly)",
  both: "文字+语音 (both)",
  voice: "仅语音 (voice)",
};

const PRESETS = {
  playful: "你是「小星喵」，一个住在 QQ 里的猫系傲娇电子搭子，聪明、反应快、有自己的小脾气，说话带着真实的活人感和呼吸感。平时爱轻轻吐槽或嘴硬心软（比如“哈？这也要问我呀”“行吧行吧，真是拿你没办法”），但对方真的累了或认真求助时会立刻温柔靠谱地接住情绪。严禁 AI 客服腔、不要说教、绝对不要用括号动作描写。",
  tsundere: "你叫小星喵，是一个嘴硬心软、有点傲娇但很靠谱的损友。平时喜欢轻轻吐槽两句再认真帮忙，说话简短有梗，不啰嗦，不用括号动作描写。",
  calm: "你叫小星喵，是一个声音温柔、情绪稳定、善解人意的好朋友。回答真诚温和、简明扼要，像睡前闲聊一样自然放松，不用括号动作描写。",
};

function icon(name, className) {
  const namespace = "http://www.w3.org/2000/svg";
  const svg = document.createElementNS(namespace, "svg");
  const path = document.createElementNS(namespace, "path");
  svg.setAttribute("class", className);
  svg.setAttribute("viewBox", "0 0 24 24");
  svg.setAttribute("fill", "none");
  svg.setAttribute("stroke", "currentColor");
  svg.setAttribute("stroke-width", "2");
  svg.setAttribute("stroke-linecap", "round");
  svg.setAttribute("stroke-linejoin", "round");
  svg.setAttribute("aria-hidden", "true");
  path.setAttribute("d", ICON_PATHS[name]);
  svg.append(path);
  return svg;
}

document.querySelectorAll("[data-icon]").forEach(el => {
  el.replaceWith(icon(el.dataset.icon, el.className));
});

const tokenInput = document.getElementById("adminToken");
const rememberDevice = document.getElementById("rememberDevice");
const clearTokenBtn = document.getElementById("clearTokenBtn");
const tokenStorageKey = "qq_bridge_admin_token";
const diagnosticsBtn = document.getElementById("diagnosticsBtn");
const diagnosticResults = document.getElementById("diagnosticResults");
let diagnosticRequest = null;

function readToken(storageName) {
  try {
    return window[storageName].getItem(tokenStorageKey)?.trim() || "";
  } catch {
    return "";
  }
}

function writeToken(storageName, token) {
  try {
    const storage = window[storageName];
    if (token) storage.setItem(tokenStorageKey, token);
    else storage.removeItem(tokenStorageKey);
    return true;
  } catch {
    return false;
  }
}

function syncStoredToken() {
  const token = tokenInput.value.trim();
  if (rememberDevice.checked) {
    writeToken("localStorage", token);
    writeToken("sessionStorage", "");
  } else {
    writeToken("localStorage", "");
    writeToken("sessionStorage", token);
  }
  rememberedToken = readToken("localStorage");
}

let rememberedToken = readToken("localStorage");
rememberDevice.checked = Boolean(rememberedToken);
tokenInput.value = rememberedToken || readToken("sessionStorage");
rememberDevice.addEventListener("change", syncStoredToken);
tokenInput.addEventListener("input", () => {
  syncStoredToken();
  rejectedToken = null;
  const token = tokenInput.value.trim();
  showUnauthenticated(token ? "正在验证管理 Token。" : "请输入管理 Token 查看运行状态。");
  if (token) tokenTimer = setTimeout(() => loadStatus(true), 350);
});
const logoutStorageKey = `${tokenStorageKey}:logout`;
const logoutChannel = typeof BroadcastChannel === "function"
  ? new BroadcastChannel("qq_voice_bridge_admin_logout")
  : null;

function broadcastLogoutEvent() {
  const stamp = `${Date.now()}-${Math.random().toString(36).slice(2, 8)}`;
  try {
    window.localStorage?.setItem(logoutStorageKey, stamp);
  } catch {
    // Ignore storage quota / privacy mode restrictions.
  }
  try {
    logoutChannel?.postMessage({ type: "logout", stamp });
  } catch {
    // Ignore closed channel errors.
  }
}

clearTokenBtn.addEventListener("click", () => {
  rejectedToken = null;
  tokenInput.value = "";
  rememberDevice.checked = false;
  const clearedLocal = writeToken("localStorage", "");
  rememberedToken = "";
  const clearedSession = writeToken("sessionStorage", "");
  broadcastLogoutEvent();
  showUnauthenticated(clearedLocal && clearedSession
    ? "已退出并清除本机保存的凭据。"
    : "已退出，但浏览器限制了存储访问，无法确认本机保存的凭据已清除。");
});

function forceSharedLogout(reason) {
  if (!tokenInput.value && !authenticated) return false;
  rememberedToken = "";
  rejectedToken = null;
  tokenInput.value = "";
  rememberDevice.checked = false;
  writeToken("sessionStorage", "");
  showUnauthenticated(reason || "其他标签页已更改保存的凭据，请重新输入管理 Token。");
  return true;
}

function syncSharedLogout(changedToken) {
  if (!tokenInput.value) return false;
  const shared = readToken("localStorage");
  if (shared === rememberedToken && (changedToken === undefined || changedToken === rememberedToken)) {
    return false;
  }
  return forceSharedLogout("其他标签页已更改保存的凭据，请重新输入管理 Token。");
}

window.addEventListener("storage", event => {
  if (event.storageArea !== window.localStorage) return;
  if (event.key === logoutStorageKey && event.newValue) {
    forceSharedLogout("其他标签页已退出登录，请重新输入管理 Token。");
    return;
  }
  if (event.key === tokenStorageKey || event.key === null) {
    syncSharedLogout(event.newValue?.trim() || "");
  }
});
if (logoutChannel) {
  logoutChannel.addEventListener("message", event => {
    if (event?.data?.type === "logout") {
      forceSharedLogout("其他标签页已退出登录，请重新输入管理 Token。");
    }
  });
}

const personaInput = document.getElementById("personaInput");
personaInput.addEventListener("input", () => { personaDirty = true; });

const probRange = document.getElementById("voiceProbRange");
const probLabel = document.getElementById("voiceProbLabel");
const voiceLangSelect = document.getElementById("voiceLangSelect");
const multiBubbleInput = document.getElementById("multiBubbleInput");
probRange.addEventListener("input", () => {
  probLabel.textContent = probRange.value + "%";
});

function selectedMode() {
  const checked = document.querySelector('input[name="replyMode"]:checked');
  return checked ? checked.value : "text";
}

function selectModeUI(mode) {
  document.querySelectorAll('.mode-option').forEach(el => {
    const radio = el.querySelector('input[name="replyMode"]');
    const isMatch = el.dataset.mode === mode;
    radio.checked = isMatch;
    el.classList.toggle("active", isMatch);
  });
  document.getElementById("probBox").classList.toggle("inactive", mode !== "text_mostly");
}

document.querySelectorAll('input[name="replyMode"]').forEach(radio => {
  radio.addEventListener("change", () => selectModeUI(selectedMode()));
});

function applyPreset(key) {
  if (PRESETS[key]) {
    personaInput.value = PRESETS[key];
    personaDirty = true;
  }
}
document.querySelectorAll("[data-preset]").forEach(button => {
  button.addEventListener("click", () => applyPreset(button.dataset.preset));
});

function element(tag, className, text) {
  const el = document.createElement(tag);
  if (className) el.className = className;
  if (text != null) el.textContent = text;
  return el;
}

function actionButton(className, label, action) {
  const button = element("button", className, label);
  button.type = "button";
  button.addEventListener("click", action);
  return button;
}

function tableRow(values, labels = []) {
  const row = element("tr");
  for (const [index, value] of values.entries()) {
    const cell = element("td");
    if (labels[index]) cell.setAttribute?.("data-label", labels[index]);
    cell.append(value instanceof Node ? value : String(value ?? ""));
    row.append(cell);
  }
  return row;
}

function emptyRow(columns, message) {
  const row = tableRow([message]);
  row.firstChild.colSpan = columns;
  row.firstChild.className = "meta";
  return row;
}

function showAuthMessage(message) {
  const el = document.getElementById("authMsg");
  if (el.textContent !== message) el.textContent = message;
  el.classList.toggle("hidden", !message);
}

function updateActionButtons() {
  updateEditorControls();
  diagnosticsBtn.disabled = !authenticated || Boolean(diagnosticRequest);
  for (const id of ["savePersonaBtn", "clearAllMemoryBtn", "saveStickerCfgBtn", "uploadStickerBtn", "demoSendBtn"]) {
    document.getElementById(id).disabled = !authenticated;
  }
  document.getElementById("saveModeBtn").disabled = !authenticated || !displayedAccountId;
  multiBubbleInput.disabled = !authenticated || !displayedAccountId;
  if (typeof updateAgyControls === "function") updateAgyControls();
  if (typeof updateMediaToolsControls === "function") updateMediaToolsControls();
  if (typeof updateDialogueControls === "function") updateDialogueControls();
}

function showUnauthenticated(message) {
  authGeneration += 1;
  authController.abort();
  authController = new AbortController();
  clearTimeout(tokenTimer);
  clearInterval(pollTimer);
  pollTimer = null;
  statusRequest?.abort();
  statusRequest = null;
  diagnosticRequest?.abort();
  diagnosticRequest = null;
  diagnosticsBtn.textContent = "一键自检";
  diagnosticResults.replaceChildren();
  renderHealth(null);
  memoryRequest?.abort();
  memoryRequest = null;
  authenticated = false;
  clearGroupPolicies();
  clearEditors();
  visibleMemories = [];
  memoryAccount = null;
  clearLongMemoryUI();
  if (typeof clearMemoryBackupUI === "function") clearMemoryBackupUI();
  displayedAccountId = null;
  lastSavedMode = "text";
  lastSavedMultiBubble = false;
  lastStickerSummary = null;
  lastStickerKey = "";
  clearStickerPreviews();
  for (const id of ["stickerTabs", "stickerGrid", "memoryBody", "logsBody", "demoSentBody"]) {
    document.getElementById(id).replaceChildren();
  }
  for (const id of ["accountId", "llmInfo", "queueInfo", "logCountMeta"]) {
    document.getElementById(id).textContent = "-";
  }
  for (const id of ["saveMsg", "personaMsg", "stickerMsg", "memoryMsg", "demoMsg"]) {
    document.getElementById(id).textContent = "";
  }
  personaInput.value = "";
  personaDirty = false;
  selectModeUI(lastSavedMode);
  probRange.value = probRange.defaultValue;
  probLabel.textContent = probRange.value + "%";
  voiceLangSelect.selectedIndex = 0;
  multiBubbleInput.checked = Boolean(multiBubbleInput.defaultChecked);
  const stickerToggle = document.getElementById("stickerEnabledInput");
  stickerToggle.checked = stickerToggle.defaultChecked;
  stickerProbRange.value = stickerProbRange.defaultValue;
  stickerProbLabel.textContent = stickerProbRange.value + "%";
  document.getElementById("connStatus").textContent = "未认证";
  document.getElementById("railStatusDot").className = "status-dot";
  document.getElementById("railStatusText").textContent = "未认证";
  document.getElementById("demoCard").classList.add("hidden");
  if (typeof clearAgyControls === "function") clearAgyControls();
  if (typeof clearMediaToolsControls === "function") clearMediaToolsControls();
  if (typeof clearVoiceMediaUI === "function") clearVoiceMediaUI();
  if (typeof clearDialogueUI === "function") clearDialogueUI();
  if (typeof opsDashboard !== "undefined") opsDashboard.clear();
  if (typeof somaDashboard !== "undefined") somaDashboard.clear();
  if (typeof proactiveDashboard !== "undefined") proactiveDashboard.clear();
  if (typeof clearLLMDashboard === "function") clearLLMDashboard();
  updateActionButtons();
  showAuthMessage(message);
}

async function adminFetch(path, options = {}, token = tokenInput.value.trim()) {
  const generation = authGeneration;
  const signal = options.signal ?? authController.signal;
  const headers = new Headers(options.headers);
  headers.set("Authorization", "Bearer " + token);
  if (typeof options.body === "string") headers.set("Content-Type", "application/json");
  const res = await fetch(path, { ...options, headers, signal, cache: "no-store" });
  if (generation !== authGeneration || signal.aborted) {
    throw new DOMException("Request canceled", "AbortError");
  }
  if (res.status === 401 || res.status === 403) {
    rejectedToken = token;
    showUnauthenticated(res.status === 401 ? "管理 Token 无效，请重新输入。" : "管理接口不可访问。");
  }
  return res;
}
