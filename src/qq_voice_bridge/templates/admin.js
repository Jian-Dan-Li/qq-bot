let displayedAccountId = null;
let lastSavedMode = "text";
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
  hakimi: "你是「哈基米」，一个住在 QQ 里的猫系傲娇电子搭子，聪明、反应快、有自己的小脾气，说话带着真实的活人感和呼吸感。平时爱轻轻吐槽或嘴硬心软（比如“哈？这也要问我呀”“行吧行吧，真是拿你没办法”），但对方真的累了或认真求助时会立刻温柔靠谱地接住情绪。严禁 AI 客服腔、不要说教、绝对不要用括号动作描写。",
  tsundere: "你叫哈基米，是一个嘴硬心软、有点傲娇但很靠谱的损友。平时喜欢轻轻吐槽两句再认真帮忙，说话简短有梗，不啰嗦，不用括号动作描写。",
  calm: "你叫哈基米，是一个声音温柔、情绪稳定、善解人意的好朋友。回答真诚温和、简明扼要，像睡前闲聊一样自然放松，不用括号动作描写。",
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

const railEl = document.querySelector(".rail");
const railNav = document.querySelector(".rail-nav");
const railLinks = Array.from(document.querySelectorAll(".rail-link"));
const railItems = railLinks
  .map(link => {
    const href = typeof link.getAttribute === "function" ? link.getAttribute("href") : link.href;
    const id = typeof href === "string" && href.startsWith("#") ? href.slice(1) : "";
    const section = id ? document.getElementById(id) : null;
    return section ? { link, section, id } : null;
  })
  .filter(Boolean);

let activeRailLink = railLinks.find(link => link.classList?.contains?.("active")) || railLinks[0] || null;
let railClickTimer = null;
let railScrollRaf = null;

function setActiveRailLink(targetLink, { scrollNav = true, behavior = "smooth" } = {}) {
  if (!targetLink) return;
  const changed = activeRailLink !== targetLink;
  activeRailLink = targetLink;
  railLinks.forEach(a => a.classList.toggle("active", a === targetLink));
  if (!changed || !scrollNav || !railNav) return;
  if (typeof railNav.scrollWidth === "number" && typeof railNav.clientWidth === "number"
      && railNav.scrollWidth > railNav.clientWidth) {
    const linkRect = targetLink.getBoundingClientRect();
    const navRect = railNav.getBoundingClientRect();
    const center = railNav.scrollLeft + linkRect.left - navRect.left + linkRect.width / 2;
    const left = Math.min(railNav.scrollWidth - railNav.clientWidth, Math.max(0, center - railNav.clientWidth / 2));
    if (typeof railNav.scrollTo === "function") {
      railNav.scrollTo({ left, behavior });
    } else {
      railNav.scrollLeft = left;
    }
  }
}

function getRailTriggerOffset() {
  const railRect = typeof railEl?.getBoundingClientRect === "function" ? railEl.getBoundingClientRect() : null;
  const isTopBar = railRect && railRect.height > 0 && railRect.height < 140;
  return (isTopBar ? railRect.height : 68) + 28;
}

function syncActiveRailFromScroll() {
  if (!railItems.length || railClickTimer !== null) return;

  const docEl = document.documentElement;
  const scrollY = typeof window.scrollY === "number" ? window.scrollY : 0;
  const innerH = typeof window.innerHeight === "number" ? window.innerHeight : 0;
  const scrollH = typeof docEl?.scrollHeight === "number" ? docEl.scrollHeight : 0;

  if (scrollH > innerH && innerH > 0 && innerH + scrollY >= scrollH - 4) {
    setActiveRailLink(railItems[railItems.length - 1].link);
    return;
  }

  const triggerY = getRailTriggerOffset();
  let current = railItems[0];
  for (const item of railItems) {
    if (typeof item.section.getBoundingClientRect !== "function") continue;
    const rect = item.section.getBoundingClientRect();
    if (rect.top <= triggerY) {
      current = item;
    } else {
      break;
    }
  }
  setActiveRailLink(current.link);
}

function scheduleRailScrollSync() {
  if (railScrollRaf !== null) return;
  if (typeof window.requestAnimationFrame === "function") {
    railScrollRaf = window.requestAnimationFrame(() => {
      railScrollRaf = null;
      syncActiveRailFromScroll();
    });
  } else {
    syncActiveRailFromScroll();
  }
}

railLinks.forEach(link => {
  link.addEventListener("click", () => {
    clearTimeout(railClickTimer);
    railClickTimer = setTimeout(() => {
      railClickTimer = null;
      scheduleRailScrollSync();
    }, 650);
    setActiveRailLink(link);
  });
});

if (railItems.length) {
  window.addEventListener("scroll", scheduleRailScrollSync, { passive: true });
  window.addEventListener("resize", scheduleRailScrollSync, { passive: true });
  window.addEventListener("hashchange", scheduleRailScrollSync);
  const workspace = document.querySelector(".workspace");
  if (workspace && window.ResizeObserver) {
    new window.ResizeObserver(scheduleRailScrollSync).observe(workspace);
  }
}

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
clearTokenBtn.addEventListener("click", () => {
  rejectedToken = null;
  tokenInput.value = "";
  rememberDevice.checked = false;
  const clearedLocal = writeToken("localStorage", "");
  rememberedToken = "";
  const clearedSession = writeToken("sessionStorage", "");
  showUnauthenticated(clearedLocal && clearedSession
    ? "已退出并清除本机保存的凭据。"
    : "已退出，但浏览器限制了存储访问，无法确认本机保存的凭据已清除。");
});

function syncSharedLogout(changedToken) {
  if (!tokenInput.value) return false;
  const shared = readToken("localStorage");
  if (shared === rememberedToken && (changedToken === undefined || changedToken === rememberedToken)) {
    return false;
  }
  rememberedToken = "";
  rejectedToken = null;
  tokenInput.value = "";
  rememberDevice.checked = false;
  writeToken("sessionStorage", "");
  showUnauthenticated("其他标签页已更改保存的凭据，请重新输入管理 Token。");
  return true;
}

window.addEventListener("storage", event => {
  if (event.storageArea === window.localStorage && (event.key === tokenStorageKey || event.key === null)) {
    syncSharedLogout(event.newValue?.trim() || "");
  }
});

const personaInput = document.getElementById("personaInput");
personaInput.addEventListener("input", () => { personaDirty = true; });

const probRange = document.getElementById("voiceProbRange");
const probLabel = document.getElementById("voiceProbLabel");
const voiceLangSelect = document.getElementById("voiceLangSelect");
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

function tableRow(values) {
  const row = element("tr");
  for (const value of values) {
    const cell = element("td");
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
  displayedAccountId = null;
  lastSavedMode = "text";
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
  const stickerToggle = document.getElementById("stickerEnabledInput");
  stickerToggle.checked = stickerToggle.defaultChecked;
  stickerProbRange.value = stickerProbRange.defaultValue;
  stickerProbLabel.textContent = stickerProbRange.value + "%";
  document.getElementById("connStatus").textContent = "未认证";
  document.getElementById("railStatusDot").className = "status-dot";
  document.getElementById("railStatusText").textContent = "未认证";
  document.getElementById("demoCard").classList.add("hidden");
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

const ttsEmotion = document.getElementById("ttsEmotion");
const ttsAux = document.getElementById("ttsAux");
const ttsAudio = document.getElementById("ttsAudio");
const ttsText = document.getElementById("ttsText");
const ttsLang = document.getElementById("ttsLang");
const ttsMsg = document.getElementById("ttsMsg");
const ttsInputs = new Map();
const tuningEdits = new Set();
let audioURL = null;
let ttsBusy = false;
let presetBusy = false;
let presets = {};
let globalPersona = "";
const presetSelect = document.getElementById("presetSelect");
const presetName = document.getElementById("presetName");
const personaMsg = document.getElementById("personaMsg");

for (const [key, label, min, max] of [
  ["top_k", "Top K", 1, 100],
  ["top_p", "Top P", 0.05, 1],
  ["temperature", "温度", 0.1, 2],
  ["repetition_penalty", "重复惩罚", 0.5, 3],
  ["speed_factor", "语速倍率", 0.5, 2],
  ["fragment_interval", "分段间隔（秒）", 0.01, 2],
]) {
  const field = element("label", "", label);
  const input = element("input");
  input.type = "number";
  input.inputMode = key === "top_k" ? "numeric" : "decimal";
  input.min = String(min);
  input.max = String(max);
  input.step = key === "top_k" ? "1" : "any";
  input.addEventListener("input", () => tuningEdits.add(key));
  field.append(input);
  document.getElementById("ttsFields").append(field);
  ttsInputs.set(key, input);
}
ttsAux.addEventListener("change", () => tuningEdits.add("use_aux_refs"));

function setOptions(select, choices, emptyLabel) {
  const previous = select.value;
  select.replaceChildren(groupPolicyOption("", emptyLabel),
    ...choices.map(value => groupPolicyOption(value, value)));
  select.value = choices.includes(previous) ? previous : "";
}

function renderTuning(tuning, defaults) {
  for (const [key, input] of ttsInputs) {
    if (!tuningEdits.has(key)) input.value = String(tuning[key] ?? "");
    if (defaults) input.placeholder = String(defaults[key] ?? "服务默认");
  }
  if (!tuningEdits.has("use_aux_refs")) ttsAux.checked = tuning.use_aux_refs ?? true;
  const badge = document.getElementById("ttsBadge");
  const count = Object.keys(tuning).length;
  badge.textContent = count ? `已覆盖 ${count} 项` : "跟随默认";
  badge.className = count ? "badge badge-ok" : "badge";
}

function clearAudio() {
  if (!audioURL) return;
  ttsAudio.pause();
  ttsAudio.removeAttribute("src");
  ttsAudio.load();
  URL.revokeObjectURL(audioURL);
  audioURL = null;
}

function updateEditorControls() {
  for (const control of [ttsAux, ...ttsInputs.values(), ttsText, ttsLang, ttsEmotion,
    ...["ttsPreview", "ttsSave", "ttsReset"].map(id => document.getElementById(id))]) {
    control.disabled = !authenticated || ttsBusy;
  }
  presetName.disabled = presetSelect.disabled = !authenticated || presetBusy;
  document.getElementById("presetSave").disabled = !authenticated || presetBusy;
  for (const id of ["presetApply", "presetDelete"]) {
    document.getElementById(id).disabled = !authenticated || presetBusy || !presetSelect.value;
  }
}

function clearEditors() {
  clearAudio();
  tuningEdits.clear();
  renderTuning({}, {});
  document.getElementById("ttsBadge").textContent = "";
  ttsText.value = ttsLang.value = ttsMsg.textContent = "";
  ttsEmotion.replaceChildren();
  ttsBusy = presetBusy = false;
  presets = {};
  globalPersona = presetName.value = presetSelect.value = "";
  presetSelect.replaceChildren();
  expandedMemory = null;
}

async function editorRequest(path, payload, audio = false) {
  const generation = authGeneration;
  const res = await adminFetch(path, payload ? { method: "POST", body: JSON.stringify(payload) } : {});
  if (generation !== authGeneration) throw new DOMException("已退出", "AbortError");
  const body = audio && res.ok ? await res.blob() : await res.json();
  if (generation !== authGeneration) throw new DOMException("已退出", "AbortError");
  if (!res.ok) throw new Error(body.error || `请求失败 (${res.status})`);
  return body;
}

async function submitTTS(action) {
  if (!authenticated || ttsBusy) return;
  const preview = action === "preview";
  const reset = action === "reset";
  const tuning = {};
  const unset = [];
  if (preview && !ttsText.value.trim()) {
    ttsMsg.textContent = "请先输入试听台词。";
    return;
  }
  if (!reset) {
    for (const [key, input] of ttsInputs) {
      if (input.validity?.valid === false) return input.reportValidity();
      if (preview && !tuningEdits.has(key)) continue;
      if (input.value !== "") tuning[key] = Number(input.value);
      else if (preview) unset.push(key);
    }
    if (!ttsAux.checked || (preview && tuningEdits.has("use_aux_refs"))) tuning.use_aux_refs = ttsAux.checked;
  }
  const generation = authGeneration;
  ttsBusy = true;
  updateEditorControls();
  ttsMsg.className = "msg";
  ttsMsg.textContent = preview ? "正在合成…" : "正在保存…";
  try {
    if (preview) {
      clearAudio();
      const blob = await editorRequest("/api/tts/preview", {
        text: ttsText.value.trim(), emotion: ttsEmotion.value, text_lang: ttsLang.value, tuning,
        ...(unset.length ? { unset } : {}),
      }, true);
      if (generation !== authGeneration) return;
      const url = URL.createObjectURL(blob);
      audioURL = url;
      ttsAudio.src = url;
      ttsMsg.textContent = "合成完成，可用播放器重听。";
      ttsAudio.play().catch(() => {
        if (generation === authGeneration && ttsAudio.src === url) ttsMsg.textContent = "请点击播放器开始试听。";
      });
    } else {
      const data = await editorRequest("/api/tts/tuning", reset ? { reset: true } : { tuning });
      if (generation !== authGeneration) return;
      statusRequest?.abort();
      tuningEdits.clear();
      renderTuning(data.tts_tuning);
      ttsMsg.textContent = reset ? "已恢复默认配置。" : "已保存，下次合成生效。";
    }
  } catch (error) {
    if (generation === authGeneration) {
      ttsMsg.className = "msg err";
      ttsMsg.textContent = error.message;
    }
  } finally {
    if (generation === authGeneration) {
      ttsBusy = false;
      updateEditorControls();
    }
  }
}

document.getElementById("ttsPreview").addEventListener("click", () => submitTTS("preview"));
document.getElementById("ttsSave").addEventListener("click", () => submitTTS("save"));
document.getElementById("ttsReset").addEventListener("click", () => submitTTS("reset"));

function renderPresets(values) {
  presets = values;
  const names = Object.keys(presets);
  setOptions(presetSelect, names, "全局人设");
  const groupSelect = groupPolicyInputs.get("persona_preset");
  if (groupSelect) setOptions(groupSelect, names, "不绑定预设");
}

presetSelect.addEventListener("change", () => {
  const name = presetSelect.value;
  presetName.value = name;
  personaDirty = Boolean(name);
  personaInput.value = name ? presets[name] : globalPersona;
  updateEditorControls();
});

async function submitPreset(action) {
  if (!authenticated || presetBusy) return;
  const name = action === "save" ? presetName.value.trim() : presetSelect.value;
  if (!name) {
    personaMsg.textContent = "请填写预设名称。";
    return;
  }
  if (action === "delete" && !window.confirm(`删除「${name}」？绑定该预设的群将恢复全局人设。`)) return;
  const generation = authGeneration;
  const payload = { action, name };
  if (action === "save") payload.persona = personaInput.value;
  presetBusy = true;
  updateEditorControls();
  personaMsg.className = "msg";
  personaMsg.textContent = "正在更新预设…";
  try {
    const data = await editorRequest("/api/persona-presets", payload);
    if (generation !== authGeneration) return;
    statusRequest?.abort();
    renderPresets(data.persona_presets);
    globalPersona = data.persona;
    presetSelect.value = presetName.value = action === "save" ? name : "";
    personaDirty = action === "save";
    if (!personaDirty) personaInput.value = globalPersona;
    personaMsg.textContent = { save: "预设已保存。", apply: "已应用到全局。", delete: "预设已删除。" }[action];
  } catch (error) {
    if (generation === authGeneration) personaMsg.textContent = error.message;
  } finally {
    if (generation === authGeneration) {
      presetBusy = false;
      updateEditorControls();
    }
  }
}

document.getElementById("presetSave").addEventListener("click", () => submitPreset("save"));
document.getElementById("presetApply").addEventListener("click", () => submitPreset("apply"));
document.getElementById("presetDelete").addEventListener("click", () => submitPreset("delete"));

function logBadgeMeta(status) {
  const s = String(status || "").toLowerCase();
  if (s === "ok" || s === "success") return { cls: "ok", icon: "check" };
  if (s === "error" || s === "failed") return { cls: "err", icon: "alert-circle" };
  if (s === "skipped" || s === "warn") return { cls: "warn", icon: "minus" };
  return { cls: "", icon: "activity" };
}

function shortTime(ts) {
  const raw = String(ts || "");
  const m = raw.match(/(\d{2}:\d{2})/);
  return m ? m[1] : raw.slice(0, 8);
}

async function loadStatus(syncForms = false, force = false) {
  const token = tokenInput.value.trim();
  if (!token || token === rejectedToken || (statusRequest && !syncForms && !force)) return;
  const generation = authGeneration;
  if (pollTimer === null) pollTimer = setInterval(() => loadStatus(false), 3000);
  statusRequest?.abort();
  const controller = new AbortController();
  statusRequest = controller;
  try {
    const res = await adminFetch("/api/status", { signal: controller.signal }, token);
    if (generation !== authGeneration || controller.signal.aborted) return;
    if (res.status === 401 || res.status === 403) return;
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const data = await res.json();
    if (generation !== authGeneration || controller.signal.aborted) return;
    const needsSync = syncForms || !authenticated;
    authenticated = true;
    showAuthMessage("");
    renderStatus(data, needsSync);
    if (needsSync) scheduleRailScrollSync();
  } catch (error) {
    if (generation === authGeneration && !controller.signal.aborted && error.name !== "AbortError") {
      showAuthMessage("暂时无法获取管理状态，稍后会自动重试。");
    }
  } finally {
    if (statusRequest === controller) statusRequest = null;
  }
}

function renderHealth(stats) {
  document.querySelectorAll("[data-count]").forEach(node => {
    node.textContent = stats?.[node.dataset.count] ?? "—";
  });
  const entries = (stats?.recent_errors || []).slice(0, 10);
  const items = entries.map(entry => element("li", "", [entry.timestamp, entry.stage, entry.message].filter(Boolean).join(" · ")));
  if (!items.length) items.push(element("li", "meta", stats ? "暂无错误" : "等待数据"));
  document.getElementById("healthErrors").replaceChildren(...items);
}

diagnosticsBtn.addEventListener("click", async () => {
  if (!authenticated || diagnosticRequest) return;
  const generation = authGeneration;
  const controller = new AbortController();
  diagnosticRequest = controller;
  updateActionButtons();
  diagnosticsBtn.textContent = "诊断中…";
  diagnosticResults.textContent = "正在检查各项服务…";
  try {
    const res = await adminFetch("/api/diagnostics", { method: "POST", signal: controller.signal });
    if (generation !== authGeneration || controller.signal.aborted) return;
    if (res.status === 429) {
      diagnosticResults.textContent = "自检过于频繁，请稍后再试。";
      return;
    }
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const results = await res.json();
    if (generation !== authGeneration || controller.signal.aborted) return;
    const services = { onebot: "OneBot", primary: "主模型", fallback: "备用模型", tts: "TTS", storage: "存储" };
    const states = { ok: ["ok", "正常"], error: ["err", "异常"], skipped: ["warn", "跳过"], unconfigured: ["warn", "未配置"] };
    const badges = Object.entries(services).map(([key, label]) => {
      const result = results[key];
      const [style, status] = Object.hasOwn(states, result?.status) ? states[result.status] : ["warn", "未知"];
      const latency = Number.isFinite(result?.latency_ms) ? ` · ${result.latency_ms} ms` : "";
      const httpLabels = { 401: "未授权", 403: "禁止访问", 404: "端点不存在", 405: "服务可达" };
      const code = result?.http_status;
      const http = Number.isInteger(code)
        ? ` · HTTP ${code}${code >= 500 ? " 服务端错误" : httpLabels[code] ? " " + httpLabels[code] : ""}`
        : "";
      return element("span", "badge badge-" + style, `${label} · ${status}${http}${latency}`);
    });
    diagnosticResults.replaceChildren(...badges);
  } catch {
    if (generation === authGeneration && !controller.signal.aborted) {
      diagnosticResults.textContent = "诊断请求失败，请重试。";
    }
  } finally {
    if (diagnosticRequest === controller) {
      diagnosticRequest = null;
      diagnosticsBtn.textContent = "一键自检";
      updateActionButtons();
    }
  }
});

function renderStatus(data, syncForms) {
  renderHealth(data.health_stats);
  globalPersona = data.persona || "";
  if (!presetBusy && (!presetSelect.children.length || JSON.stringify(data.persona_presets || {}) !== JSON.stringify(presets))) {
    renderPresets(data.persona_presets || {});
  }
  if (!ttsBusy) {
    renderTuning(data.tts_tuning || {}, data.tts_tuning_defaults || {});
    const emotions = data.tts_emotions || [];
    if (ttsEmotion.children.length !== emotions.length + 1 ||
        emotions.some((name, index) => ttsEmotion.children[index + 1].value !== name)) {
      setOptions(ttsEmotion, emotions, "默认情绪");
    }
  }
  renderGroupPolicies(data);
  const s = data.session;
  const badge = s.connected
    ? (s.authorized ? element("span", "badge badge-ok", "已连接") : element("span", "badge badge-warn", "账号不匹配"))
    : element("span", "badge badge-err", "未连接");
  const connStatus = document.getElementById("connStatus");
  connStatus.replaceChildren(badge);
  if (s.reason) connStatus.append(" ", element("span", "meta", s.reason));

  const railDot = document.getElementById("railStatusDot");
  const railText = document.getElementById("railStatusText");
  railDot.className = "status-dot " + (s.connected ? (s.authorized ? "ok" : "warn") : "err");
  railText.textContent = s.connected ? (s.authorized ? "在线" : "待核验") : "离线";

  const acctChanged = displayedAccountId !== s.account_id;
  displayedAccountId = s.account_id;
  document.getElementById("accountId").textContent = s.account_id
    ? (s.nickname ? `${s.account_id} (${s.nickname})` : s.account_id)
    : "未登录";
  const chatLabel = data.natural_chat_enabled ? "自然对话" : "仅指令";
  document.getElementById("llmInfo").textContent = `${data.llm_provider} / ${data.llm_model} · ${chatLabel}`;
  document.getElementById("queueInfo").textContent =
    `${data.worker.busy ? 1 : 0} 运行 / ${data.worker.pending} 等待（上限 ${data.worker.max_pending}）`;

  if (syncForms || acctChanged) {
    lastSavedMode = data.current_mode || "text";
    selectModeUI(lastSavedMode);
    const pct = Math.round((data.occasional_voice_prob ?? 0.25) * 100);
    probRange.value = String(pct);
    probLabel.textContent = pct + "%";
    voiceLangSelect.value = data.voice_language || "same";
  }
  if (!personaDirty) {
    personaInput.value = data.persona || "";
    personaDirty = false;
  }
  if (syncForms) {
    document.getElementById("stickerEnabledInput").checked = data.sticker_enabled !== false;
    const spct = Math.round((data.sticker_prob ?? 0.25) * 100);
    document.getElementById("stickerProbRange").value = String(spct);
    document.getElementById("stickerProbLabel").textContent = spct + "%";
  }
  if (data.stickers) {
    const key = JSON.stringify(data.stickers.items || {});
    if (syncForms || key !== lastStickerKey) {
      lastStickerKey = key;
      lastStickerSummary = data.stickers;
      renderStickers();
    }
  }
  updateActionButtons();

  const account = s.connected && s.authorized ? s.account_id : null;
  const memories = data.memories || [];
  if (memoryAccount !== account || syncForms || JSON.stringify(visibleMemories) !== JSON.stringify(memories)) {
    if (memoryAccount !== account) expandedMemory = null;
    memoryAccount = account;
    renderMemoryRows(memories);
  }
  if (expandedMemory && expandedMemory.summary !== memorySummary(expandedMemory)) {
    refreshMemory(expandedMemory);
  }

  const logs = data.logs || [];
  document.getElementById("logCountMeta").textContent = `${logs.length} 条`;
  const logRows = logs.map(l => {
    const bm = logBadgeMeta(l.status);
    const row = element("li", "timeline-item");
    const card = element("div", "timeline-card");
    const marker = element("div", `timeline-badge ${bm.cls}`);
    marker.append(icon(bm.icon, "icon-sm"));
    const body = element("div", "timeline-body");
    const title = element("div", "timeline-top");
    title.append(element("span", "", `${l.command} · ${l.status}`), element("span", "meta", `${l.elapsed_ms} ms`));
    const subtitle = element("div", "timeline-sub");
    subtitle.append(element("code", "", l.request_id), ` · ${l.mode} · ${l.stage}`);
    body.append(title, subtitle);
    if (l.detail) body.append(element("div", "timeline-detail", l.detail));
    card.append(marker, body);
    row.append(element("div", "timeline-time", shortTime(l.timestamp)), card);
    return row;
  });
  document.getElementById("logsBody").replaceChildren(...(logRows.length
    ? logRows : [element("li", "timeline-empty", "暂无日志")]));

  const demoCard = document.getElementById("demoCard");
  demoCard.classList.toggle("hidden", !data.demo_mode);
  if (data.demo_mode) {
    const sent = data.demo_sent || [];
    const rows = sent.map(m => tableRow([
      m.timestamp, element("code", "", `${m.chat_type}:${m.target_id}`), m.kind, m.content,
    ]));
    document.getElementById("demoSentBody").replaceChildren(...(rows.length
      ? rows : [emptyRow(4, "暂无模拟发送记录")]));
  }
}

const GROUP_POLICY_FIELDS = {
  muted: { label: "静音", on: "静音", off: "正常" },
  keyword_enabled: { label: "关键词唤醒" },
  chime_enabled: { label: "主动插话" },
  chime_cooldown_sec: { label: "插话冷却（秒）", min: 0 },
  chime_prob: { label: "插话概率（0–1）", min: 0, max: 1 },
  chime_min_msgs: { label: "插话最少消息数", min: 1, step: 1 },
  other_cooldown_sec: { label: "普通回复冷却（秒）", min: 0 },
  vip_cooldown_sec: { label: "VIP 回复冷却（秒）", min: 0 },
  repeat_enabled: { label: "+1 复读" },
  repeat_cooldown_sec: { label: "复读冷却（秒）", min: 0 },
  poke_enabled: { label: "拍一拍回复" },
  summary_enabled: { label: "群聊总结" },
  persona_preset: { label: "本群专属人设" },
  persona: { label: "自定义人设" },
};
const GROUP_POLICY_PRESET = {
  muted: false, keyword_enabled: false, chime_enabled: false, other_cooldown_sec: 120,
  repeat_enabled: false, poke_enabled: false,
};
const groupPolicyGroup = document.getElementById("groupPolicyGroup");
const groupPolicyFields = document.getElementById("groupPolicyFields");
const groupPolicyBadge = document.getElementById("groupPolicyBadge");
const groupPolicyMsg = document.getElementById("groupPolicyMsg");
const groupPolicyPreset = document.getElementById("groupPolicyPreset");
const groupPolicyMute = document.getElementById("groupPolicyMute");
const groupPolicyReset = document.getElementById("groupPolicyReset");
const groupPolicySave = document.getElementById("groupPolicySave");
const groupPolicyInputs = new Map();
let groupPolicyIds = [];
let groupPolicyDefaults = {};
let groupPolicies = {};
let groupPolicyDirty = false;
let groupPolicySaving = false;

function groupPolicyOption(value, label) {
  const option = element("option", "", label);
  option.value = value;
  return option;
}

function updateGroupPolicyControls() {
  groupPolicyGroup.disabled = !authenticated || groupPolicySaving || !groupPolicyIds.length;
  const disabled = groupPolicyGroup.disabled || !groupPolicyIds.includes(groupPolicyGroup.value);
  for (const control of [groupPolicyPreset, groupPolicyMute, groupPolicyReset, groupPolicySave,
    ...groupPolicyInputs.values()]) {
    control.disabled = disabled;
  }
}

function renderGroupPolicyBadge() {
  const groupId = groupPolicyGroup.value;
  const overrides = groupPolicies[groupId] ?? {};
  const muted = overrides.muted ?? groupPolicyDefaults.muted;
  const customized = Object.keys(overrides).length > 0;
  groupPolicyBadge.className = "badge" + (muted ? " badge-warn" : customized ? " badge-ok" : "");
  groupPolicyBadge.textContent = groupId ? (muted ? "已静音" : customized ? "已自定义" : "跟随全局") : "";
}

function renderGroupPolicyForm() {
  groupPolicyInputs.clear();
  groupPolicyFields.replaceChildren();
  const groupId = groupPolicyGroup.value;
  if (groupId) {
    const overrides = groupPolicies[groupId] ?? {};
    for (const [key, field] of Object.entries(GROUP_POLICY_FIELDS)) {
      const row = element("label", "group-policy-field");
      const defaultValue = groupPolicyDefaults[key];
      const input = element(key === "persona" ? "textarea" : field.min === undefined ? "select" : "input");
      if (key === "persona_preset") {
        setOptions(input, Object.keys(presets), "不绑定预设");
      } else if (key === "persona") {
        input.placeholder = "留空继承全局";
        input.maxLength = 2000;
      } else if (field.min === undefined) {
        const on = field.on ?? "开启";
        const off = field.off ?? "关闭";
        input.append(groupPolicyOption("", `全局 · ${defaultValue ? on : off}`),
          groupPolicyOption("true", on), groupPolicyOption("false", off));
      } else {
        input.type = "number";
        input.min = String(field.min);
        input.step = String(field.step ?? "any");
        if (field.max !== undefined) input.max = String(field.max);
        input.placeholder = `全局 ${defaultValue}`;
      }
      input.value = Object.hasOwn(overrides, key) ? String(overrides[key]) : "";
      input.addEventListener("input", () => {
        groupPolicyDirty = true;
        if (key === "persona_preset" && input.value) groupPolicyInputs.get("persona").value = "";
        if (key === "persona" && input.value.trim()) groupPolicyInputs.get("persona_preset").value = "";
      });
      row.append(element("span", "", field.label), input);
      groupPolicyFields.append(row);
      groupPolicyInputs.set(key, input);
    }
  }
  groupPolicyDirty = false;
  renderGroupPolicyBadge();
  updateGroupPolicyControls();
}

function renderGroupPolicies(data) {
  if (groupPolicySaving) return;
  const previousId = groupPolicyGroup.value;
  const previousOverrides = groupPolicies[previousId];
  const previousDefaults = groupPolicyDefaults;
  const ids = (data.allowed_group_ids ?? []).filter(id => typeof id === "string" && /^[0-9]+$/.test(id));
  groupPolicyDefaults = data.group_policy_defaults ?? {};
  groupPolicies = data.group_policies ?? {};
  if (JSON.stringify(ids) !== JSON.stringify(groupPolicyIds)) {
    groupPolicyIds = ids;
    groupPolicyGroup.replaceChildren(...ids.map(id => groupPolicyOption(id, id)));
    groupPolicyGroup.value = ids.includes(previousId) ? previousId : (ids[0] ?? "");
  }
  if (!ids.length) groupPolicyMsg.textContent = "群白名单为空，请先配置允许的群号。";
  if (previousId !== groupPolicyGroup.value) {
    if (ids.length) groupPolicyMsg.textContent = "";
    renderGroupPolicyForm();
  } else if (!groupPolicyDirty && (
    JSON.stringify(previousOverrides) !== JSON.stringify(groupPolicies[previousId])
    || JSON.stringify(previousDefaults) !== JSON.stringify(groupPolicyDefaults)
  )) {
    renderGroupPolicyForm();
  } else {
    renderGroupPolicyBadge();
    updateGroupPolicyControls();
  }
}

function clearGroupPolicies() {
  groupPolicyIds = [];
  groupPolicyDefaults = {};
  groupPolicies = {};
  groupPolicySaving = false;
  groupPolicyGroup.replaceChildren();
  groupPolicyGroup.value = "";
  groupPolicyMsg.textContent = "";
  renderGroupPolicyForm();
}

groupPolicyGroup.addEventListener("change", () => {
  groupPolicyMsg.textContent = "";
  renderGroupPolicyForm();
});

function fillGroupPolicyPreset(values, message) {
  if (groupPolicySave.disabled) return;
  for (const [key, value] of Object.entries(values)) {
    groupPolicyInputs.get(key).value = String(value);
  }
  groupPolicyDirty = true;
  groupPolicyMsg.textContent = message;
}

groupPolicyPreset.addEventListener("click", () => fillGroupPolicyPreset(
  GROUP_POLICY_PRESET, "已填入低打扰预设，确认后点击「保存本群策略」。"
));
groupPolicyMute.addEventListener("click", () => fillGroupPolicyPreset(
  { muted: true }, "已选中静音，保存后暂停本群自动回复。"
));

async function saveGroupPolicy(reset) {
  if (groupPolicySave.disabled) return;
  const generation = authGeneration;
  const groupId = groupPolicyGroup.value;
  const policy = {};
  if (!reset) {
    for (const [key, input] of groupPolicyInputs) {
      if (input.validity?.valid === false) {
        input.reportValidity();
        groupPolicyMsg.textContent = `请检查「${GROUP_POLICY_FIELDS[key].label}」的数值。`;
        return;
      }
      if (input.value !== "") {
        if (key === "persona" || key === "persona_preset") policy[key] = input.value.trim();
        else policy[key] = GROUP_POLICY_FIELDS[key].min === undefined ? input.value === "true" : Number(input.value);
      }
    }
  }
  groupPolicySaving = true;
  updateGroupPolicyControls();
  groupPolicyMsg.textContent = "正在保存…";
  try {
    const response = await adminFetch("/api/group-policy", {
      method: "POST",
      body: JSON.stringify(reset ? { group_id: groupId, reset: true } : { group_id: groupId, policy }),
    });
    if (generation !== authGeneration) return;
    const data = await response.json();
    if (generation !== authGeneration) return;
    if (!response.ok) throw new Error(data.error || "保存失败，请重试。");
    // Prevent an older poll from replacing the settings returned by the write.
    statusRequest?.abort();
    statusRequest = null;
    groupPolicies = data.group_policies;
    renderGroupPolicyForm();
    groupPolicyMsg.textContent = reset ? "已恢复跟随全局。" : "本群策略已保存并生效。";
  } catch (error) {
    if (generation === authGeneration) groupPolicyMsg.textContent = error.message || "保存失败，请重试。";
  } finally {
    if (generation === authGeneration) {
      groupPolicySaving = false;
      updateGroupPolicyControls();
    }
  }
}

groupPolicySave.addEventListener("click", () => saveGroupPolicy(false));
groupPolicyReset.addEventListener("click", () => saveGroupPolicy(true));

document.getElementById("refreshBtn").addEventListener("click", () => {
  clearTimeout(tokenTimer);
  rejectedToken = null;
  loadStatus(true);
});

document.getElementById("saveModeBtn").addEventListener("click", async () => {
  const generation = authGeneration;
  const msgEl = document.getElementById("saveMsg");
  msgEl.className = "msg";
  msgEl.textContent = "正在保存...";
  const desiredMode = selectedMode();
  const prob = Number(probRange.value) / 100.0;
  try {
    const res = await adminFetch("/api/mode", {
      method: "POST",
      body: JSON.stringify({
        account_id: displayedAccountId,
        mode: desiredMode,
        occasional_voice_prob: prob,
        voice_language: voiceLangSelect.value,
      }),
    });
    if (generation !== authGeneration) return;
    const body = await res.json();
    if (generation !== authGeneration) return;
    if (!res.ok) {
      selectModeUI(lastSavedMode);
      msgEl.className = "msg err";
      msgEl.textContent = `保存失败 (${res.status})：${body.error || "未知错误"}`;
      return;
    }
    lastSavedMode = body.mode;
    msgEl.className = "msg ok";
    msgEl.textContent = `已保存账号 ${body.account_id} 为 ${MODE_LABELS[body.mode] || body.mode}（v${body.version}）`;
    await loadStatus(true);
  } catch (err) {
    if (generation !== authGeneration) return;
    selectModeUI(lastSavedMode);
    msgEl.className = "msg err";
    msgEl.textContent = "请求异常：" + err;
  }
});

document.getElementById("savePersonaBtn").addEventListener("click", async () => {
  const generation = authGeneration;
  const msgEl = document.getElementById("personaMsg");
  msgEl.className = "msg";
  msgEl.textContent = "正在保存人设...";
  try {
    const res = await adminFetch("/api/persona", {
      method: "POST",
      body: JSON.stringify({ persona: personaInput.value }),
    });
    if (generation !== authGeneration) return;
    const body = await res.json();
    if (generation !== authGeneration) return;
    if (!res.ok) {
      msgEl.className = "msg err";
      msgEl.textContent = `保存失败 (${res.status})：${body.error || "未知错误"}`;
      return;
    }
    personaDirty = false;
    presetSelect.value = presetName.value = "";
    globalPersona = body.persona;
    updateEditorControls();
    msgEl.className = "msg ok";
    msgEl.textContent = "人设已保存，下一条回复生效。";
  } catch (err) {
    if (generation !== authGeneration) return;
    msgEl.className = "msg err";
    msgEl.textContent = "请求异常：" + err;
  }
});

let expandedMemory = null;
let visibleMemories = [];
let memoryAccount = null;

function memorySummary(view) {
  return JSON.stringify(visibleMemories.find(m => m.account_id === view.account && m.chat_key === view.key));
}

function renderMemoryRows(mems) {
  visibleMemories = mems;
  if (expandedMemory && !mems.some(m => m.chat_key === expandedMemory.key && m.account_id === memoryAccount)) {
    expandedMemory = null;
  }
  const memoryRows = [];
  for (const m of mems) {
    const session = element("div", "memory-session");
    const active = m.account_id === memoryAccount;
    const open = active && expandedMemory?.key === m.chat_key;
    const link = active
      ? actionButton("secondary small", (open ? "收起 " : "展开 ") + m.chat_key, () => toggleMemory(m.chat_key))
      : element("code", "", m.chat_key);
    if (active) link.setAttribute("aria-expanded", String(open));
    session.append(link, element("span", "meta", `账号 ${m.account_id}`));
    const actions = element("div", "memory-actions");
    const target = `账号 ${m.account_id} 的会话 ${m.chat_key}`;
    actions.append(element("span", "", `${m.messages} 条 / ${m.turns} 轮`), actionButton("danger small", "清空会话", () => {
      if (!memoryRequest && window.confirm(`确认清空${target}的 ${m.messages} 条历史消息（${m.turns} 轮）？`)) {
        clearMemory({ account_id: m.account_id, chat_key: m.chat_key }, target);
      }
    }));
    memoryRows.push(tableRow([session, actions, m.last_timestamp, m.last_preview]));
    if (open) {
      const detailRow = tableRow([expandedMemory.panel]);
      detailRow.firstChild.colSpan = 4;
      memoryRows.push(detailRow);
    }
  }
  document.getElementById("memoryBody").replaceChildren(...(memoryRows.length
    ? memoryRows : [emptyRow(4, "暂无活跃对话记忆")]));
  updateMemoryButtons();
  scheduleRailScrollSync();
}

function toggleMemory(key) {
  if (!authenticated || memoryRequest || !memoryAccount || expandedMemory?.deleting) return;
  expandedMemory = expandedMemory?.key === key ? null : {
    key, account: memoryAccount, panel: element("div", "memory-detail"),
  };
  renderMemoryRows(visibleMemories);
  if (expandedMemory) return refreshMemory(expandedMemory);
}

async function refreshMemory(view, index) {
  if (!authenticated || expandedMemory !== view || view.busy || memoryRequest) return;
  const deleting = index !== undefined;
  if (deleting && !window.confirm("确认删除这一条记忆？")) return;
  const generation = authGeneration;
  const current = () => generation === authGeneration && expandedMemory === view && memoryAccount === view.account;
  view.busy = true;
  view.deleting = deleting;
  const { key, panel } = view;
  panel.replaceChildren(element("span", "meta", deleting ? "正在删除…" : "正在读取…"));
  scheduleRailScrollSync();
  let summary = memorySummary(view);
  try {
    if (deleting) {
      await editorRequest("/api/memory/delete-item", { chat_key: key, index, revision: view.revision });
      if (!current()) return;
      loadStatus(false, true);
      summary = memorySummary(view);
    }
    const data = await editorRequest("/api/memory/session?chat_key=" + encodeURIComponent(key));
    if (!current()) return;
    if (data.account_id !== view.account || data.chat_key !== key) throw new Error("会话已切换，请刷新。");
    if (summary !== memorySummary(view)) return;
    view.summary = summary;
    view.revision = data.revision;
    const items = data.messages.map(message => {
      const item = element("div", "memory-item");
      const header = element("div", "row");
      const role = message.role === "user" ? "用户" : "助手";
      header.append(element("strong", "", role), element("span", "meta", message.timestamp),
        actionButton("danger small", "删除", () => refreshMemory(view, message.index)));
      item.append(header, element("p", "memory-content", message.content));
      return item;
    });
    panel.replaceChildren(...(items.length ? items : [element("span", "meta", "会话暂无消息。")]));
  } catch (error) {
    if (current()) panel.replaceChildren(element("span", "msg err", error.message));
  } finally {
    view.busy = view.deleting = false;
    if (current()) {
      scheduleRailScrollSync();
      if (summary !== memorySummary(view)) refreshMemory(view);
    }
  }
}

function updateMemoryButtons() {
  for (const button of document.querySelectorAll("#sec-memory button")) {
    button.disabled = !authenticated || Boolean(memoryRequest);
  }
}

async function clearMemory(scope, target) {
  if (!authenticated || memoryRequest) return;
  const generation = authGeneration;
  const request = new AbortController();
  memoryRequest = request;
  updateMemoryButtons();
  const msgEl = document.getElementById("memoryMsg");
  msgEl.className = "msg";
  msgEl.textContent = `正在清空${target}的历史消息…`;
  try {
    const res = await adminFetch("/api/memory/clear", {
      method: "POST",
      signal: request.signal,
      body: JSON.stringify(scope),
    });
    if (generation !== authGeneration || memoryRequest !== request) return;
    const body = await res.json();
    if (generation !== authGeneration || memoryRequest !== request) return;
    if (!res.ok) {
      msgEl.className = "msg err";
      msgEl.textContent = `清空失败 (${res.status})：${body.error || "未知错误"}`;
      return;
    }
    msgEl.className = "msg ok";
    expandedMemory = null;
    renderMemoryRows(visibleMemories);
    msgEl.textContent = `已清空${target}的 ${body.cleared} 条历史消息。`;
    await loadStatus(false, true);
  } catch (error) {
    if (generation !== authGeneration || memoryRequest !== request) return;
    msgEl.className = "msg err";
    msgEl.textContent = "清空失败，请重试。";
  } finally {
    if (memoryRequest === request) {
      memoryRequest = null;
      updateMemoryButtons();
    }
  }
}

document.getElementById("clearAllMemoryBtn").addEventListener("click", () => {
  if (window.confirm("确认清空所有账号的对话记忆？")) clearMemory({ scope: "all", confirm: true }, "所有账号");
});

const stickerProbRange = document.getElementById("stickerProbRange");
const stickerProbLabel = document.getElementById("stickerProbLabel");
stickerProbRange.addEventListener("input", () => {
  stickerProbLabel.textContent = stickerProbRange.value + "%";
});

function clearStickerPreviews() {
  previewObserver?.disconnect();
  previewObserver = null;
  previewRequest?.abort();
  previewRequest = null;
  for (const url of previewURLs) URL.revokeObjectURL(url);
  previewURLs.clear();
}

function stickerPath(category, name) {
  return `/api/stickers/${encodeURIComponent(category)}/${encodeURIComponent(name)}`;
}

async function loadStickerPreview(el, item, signal) {
  const generation = authGeneration;
  try {
    const res = await adminFetch(stickerPath(item.category, item.name), { signal });
    if (generation !== authGeneration || signal.aborted) return;
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const blob = await res.blob();
    if (generation !== authGeneration || signal.aborted) return;
    const url = URL.createObjectURL(blob);
    previewURLs.add(url);
    const img = element("img");
    img.alt = item.name;
    img.addEventListener("error", () => {
      if (signal.aborted) return;
      URL.revokeObjectURL(url);
      previewURLs.delete(url);
      el.textContent = "预览不可用";
      img.replaceWith(el);
    });
    img.src = url;
    el.replaceWith(img);
  } catch (error) {
    if (generation === authGeneration && !signal.aborted && error.name !== "AbortError") {
      el.textContent = "预览不可用";
    }
  }
}

function renderStickers() {
  clearStickerPreviews();
  const summary = lastStickerSummary;
  if (!summary || !authenticated) return;
  const cats = summary.categories || {};
  const counts = summary.counts || {};
  const itemsByCat = summary.items || {};
  const tabsEl = document.getElementById("stickerTabs");
  const gridEl = document.getElementById("stickerGrid");

  const tabs = [["all", "全部", summary.total || 0],
    ...Object.entries(cats).map(([cat, label]) => [cat, label, counts[cat] || 0])];
  tabsEl.replaceChildren(...tabs.map(([cat, label, count]) => {
    const button = actionButton("sticker-tab", `${label} (${count})`, () => {
      if (selectedStickerFilter === cat) return;
      selectedStickerFilter = cat;
      renderStickers();
    });
    button.classList.toggle("active", selectedStickerFilter === cat);
    return button;
  }));

  const items = selectedStickerFilter === "all" ? Object.values(itemsByCat).flat() : itemsByCat[selectedStickerFilter] || [];
  if (!items.length) {
    gridEl.replaceChildren(element("div", "meta", "该分类暂无表情包"));
    scheduleRailScrollSync();
    return;
  }

  previewRequest = new AbortController();
  const { signal } = previewRequest;
  const previews = new Map();
  const cards = items.map(it => {
    const card = element("div", "sticker-item");
    const placeholder = element("div", "sticker-preview meta", "预览");
    const kb = Math.max(1, Math.round((it.size || 0) / 1024));
    const label = element("div", "sticker-meta", `${cats[it.category] || it.category} · ${kb}KB`);
    card.append(placeholder, label, actionButton("danger small", "删除", () => deleteSticker(it.category, it.name)));
    previews.set(placeholder, it);
    return card;
  });
  gridEl.replaceChildren(...cards);
  scheduleRailScrollSync();
  const observer = new IntersectionObserver(entries => {
    if (signal.aborted) return;
    for (const { target, isIntersecting } of entries) {
      if (!isIntersecting) continue;
      observer.unobserve(target);
      loadStickerPreview(target, previews.get(target), signal);
      previews.delete(target);
    }
  }, { rootMargin: "160px" });
  previewObserver = observer;
  for (const placeholder of previews.keys()) observer.observe(placeholder);
}

document.getElementById("saveStickerCfgBtn").addEventListener("click", async () => {
  const generation = authGeneration;
  const msgEl = document.getElementById("stickerMsg");
  msgEl.className = "msg";
  msgEl.textContent = "正在保存表情包设置...";
  try {
    const res = await adminFetch("/api/stickers/settings", {
      method: "POST",
      body: JSON.stringify({
        enabled: document.getElementById("stickerEnabledInput").checked,
        prob: Number(stickerProbRange.value) / 100.0,
      }),
    });
    if (generation !== authGeneration) return;
    const body = await res.json();
    if (generation !== authGeneration) return;
    if (!res.ok) {
      msgEl.className = "msg err";
      msgEl.textContent = `保存失败 (${res.status})：${body.error || "未知错误"}`;
      return;
    }
    msgEl.className = "msg ok";
    msgEl.textContent = `已保存：${body.sticker_enabled ? "已启用" : "已关闭"}，概率 ${Math.round(body.sticker_prob * 100)}%`;
  } catch (err) {
    if (generation !== authGeneration) return;
    msgEl.className = "msg err";
    msgEl.textContent = "请求异常：" + err;
  }
});

document.getElementById("uploadStickerBtn").addEventListener("click", async () => {
  const generation = authGeneration;
  const msgEl = document.getElementById("stickerMsg");
  const input = document.getElementById("stickerFileInput");
  const cat = document.getElementById("stickerUploadCategory").value;
  if (!input.files || !input.files.length) {
    msgEl.className = "msg err";
    msgEl.textContent = "请先选择图片文件。";
    return;
  }
  msgEl.className = "msg";
  msgEl.textContent = `正在上传 ${input.files.length} 张图片...`;
  const form = new FormData();
  form.append("category", cat);
  for (const f of input.files) form.append("file", f);
  try {
    const res = await adminFetch("/api/stickers/upload", {
      method: "POST",
      body: form,
    });
    if (generation !== authGeneration) return;
    const body = await res.json();
    if (generation !== authGeneration) return;
    if (!res.ok) {
      msgEl.className = "msg err";
      msgEl.textContent = `上传失败 (${res.status})：${body.error || body.errors?.join("；") || "未知错误"}`;
      return;
    }
    input.value = "";
    lastStickerSummary = body.stickers;
    lastStickerKey = JSON.stringify((body.stickers || {}).items || {});
    selectedStickerFilter = cat;
    renderStickers();
    const errHint = (body.errors && body.errors.length) ? `（失败 ${body.errors.length} 张：${body.errors.join("; ")}）` : "";
    msgEl.className = (body.uploaded && body.uploaded.length) ? "msg ok" : "msg err";
    msgEl.textContent = `已上传 ${(body.uploaded || []).length} 张到 ${cat}${errHint}`;
  } catch (err) {
    if (generation !== authGeneration) return;
    msgEl.className = "msg err";
    msgEl.textContent = "上传异常：" + err;
  }
});

async function deleteSticker(cat, name) {
  const generation = authGeneration;
  const msgEl = document.getElementById("stickerMsg");
  msgEl.className = "msg";
  try {
    const res = await adminFetch(stickerPath(cat, name), { method: "DELETE" });
    if (generation !== authGeneration) return;
    const body = await res.json();
    if (generation !== authGeneration) return;
    if (!res.ok) {
      msgEl.className = "msg err";
      msgEl.textContent = `删除失败 (${res.status})：${body.error || "未知错误"}`;
      return;
    }
    lastStickerSummary = body.stickers;
    lastStickerKey = JSON.stringify((body.stickers || {}).items || {});
    renderStickers();
    msgEl.className = "msg ok";
    msgEl.textContent = `已删除 ${name}`;
  } catch (error) {
    if (generation !== authGeneration) return;
    msgEl.className = "msg err";
    msgEl.textContent = "删除失败，请重试。";
  }
}

async function sendDemo(text) {
  const generation = authGeneration;
  const msgEl = document.getElementById("demoMsg");
  msgEl.className = "msg";
  msgEl.textContent = "发送模拟消息...";
  try {
    const res = await adminFetch("/api/demo/simulate", { method: "POST", body: JSON.stringify({ text }) });
    if (generation !== authGeneration) return;
    const body = await res.json();
    if (generation !== authGeneration) return;
    if (!res.ok) {
      msgEl.className = "msg err";
      msgEl.textContent = `模拟失败 (${res.status})：${body.error || "未知错误"}`;
      return;
    }
    msgEl.className = "msg ok";
    msgEl.textContent = body.accepted ? `已入队处理：${text}` : `未触发：${text}`;
    setTimeout(() => {
      if (generation === authGeneration) loadStatus(false);
    }, 500);
  } catch (error) {
    if (generation !== authGeneration) return;
    msgEl.className = "msg err";
    msgEl.textContent = "发送失败，请重试。";
  }
}

document.querySelectorAll("[data-demo-text]").forEach(button => {
  button.addEventListener("click", () => {
    const text = button.dataset.demoText;
    document.getElementById("demoInput").value = text;
    sendDemo(text);
  });
});

document.getElementById("demoSendBtn").addEventListener("click", () => {
  sendDemo(document.getElementById("demoInput").value);
});

window.addEventListener("pagehide", () => {
  clearTimeout(railClickTimer);
  railClickTimer = null;
  clearAudio();
  statusRequest?.abort();
  clearStickerPreviews();
});
window.addEventListener("pageshow", event => {
  scheduleRailScrollSync();
  if (event.persisted && !syncSharedLogout()) loadStatus(true);
});

showUnauthenticated(tokenInput.value ? "正在验证管理 Token。" : "请输入管理 Token 查看运行状态。");
scheduleRailScrollSync();
loadStatus(true);
