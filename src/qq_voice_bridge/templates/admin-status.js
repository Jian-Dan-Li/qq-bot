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
  if (pollTimer === null) pollTimer = setInterval(() => {
    if (document.hidden) return;
    loadStatus(false);
  }, 3000);
  statusRequest?.abort();
  const controller = new AbortController();
  statusRequest = controller;
  try {
    const res = await adminFetch("/api/status", { signal: controller.signal }, token);
    if (generation !== authGeneration || controller.signal.aborted) return;
    if (res.status === 401 || res.status === 403) return;
    if (res.status === 429) {
      showAuthMessage("认证尝试过于频繁，稍后会自动重试。");
      return;
    }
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
    const services = { onebot: "OneBot", primary: "主模型", fallback: "备用模型", agy: "Antigravity", tts: "TTS", storage: "存储" };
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

const AGY_PRESET_MODELS = new Set([
  "gemini-helium-low",
  "gemini-helium-medium",
  "gemini-4-hydrogen-medium",
  "gemini-4-hydrogen-low",
  "gemini-4-neon-low",
  "gemini-4-neon-medium",
  "gemini-4-hydrogen-high",
]);
let agyEnabledState = false;
let agyCircuitOpen = false;
let agyBusy = false;
let agyModelDirty = false;
let agyModelDefault = "";
let agyModelOverride = "";
const AGY_DEFAULT_HINT = "切换后无需重启服务，下一轮对话自动按新模型开启会话并重置熔断状态。";

const agyCard = document.getElementById("sec-agy");
const agyCircuitBadge = document.getElementById("agyCircuitBadge");
const agyModelPreset = document.getElementById("agyModelPreset");
const agyModelCustom = document.getElementById("agyModelCustom");
const agyModelHint = document.getElementById("agyModelHint");
const agyModelSaveBtn = document.getElementById("agyModelSaveBtn");
const agyModelResetBtn = document.getElementById("agyModelResetBtn");
const agyCircuitResetBtn = document.getElementById("agyCircuitResetBtn");
const agyModelMsg = document.getElementById("agyModelMsg");

function updateAgyControls() {
  const canEdit = authenticated && agyEnabledState && !agyBusy;
  agyModelPreset.disabled = !canEdit;
  agyModelCustom.disabled = !canEdit;
  agyModelSaveBtn.disabled = !canEdit;
  agyModelResetBtn.disabled = !canEdit;
  agyCircuitResetBtn.disabled = !canEdit || !agyCircuitOpen;
}

function clearAgyControls() {
  agyEnabledState = false;
  agyCircuitOpen = false;
  agyBusy = false;
  agyModelDirty = false;
  agyModelDefault = "";
  agyModelOverride = "";
  agyCard.classList.add("hidden");
  agyModelPreset.value = "";
  agyModelCustom.value = "";
  agyModelHint.textContent = AGY_DEFAULT_HINT;
  agyCircuitBadge.className = "badge";
  agyCircuitBadge.textContent = "运行正常";
  agyModelMsg.textContent = "";
  updateAgyControls();
}

function renderAgyControls(data, syncForms) {
  agyEnabledState = Boolean(data.agy_enabled);
  agyCard.classList.toggle("hidden", !agyEnabledState);
  if (!agyEnabledState) {
    agyCircuitOpen = false;
    updateAgyControls();
    return;
  }
  const circuit = data.agy_circuit || {};
  agyCircuitOpen = Boolean(circuit.open);
  if (agyCircuitOpen) {
    const why = circuit.reason === "rate_limited" ? "限流退避" : "连续失败退避";
    agyCircuitBadge.className = "badge badge-warn";
    agyCircuitBadge.textContent = `${why} · 剩 ${circuit.remaining_sec || 0}s`;
  } else {
    agyCircuitBadge.className = "badge badge-ok";
    agyCircuitBadge.textContent = "运行正常";
  }

  agyModelDefault = data.agy_model_default || data.agy_model || "";
  agyModelOverride = data.agy_model_override || "";
  const override = agyModelOverride;
  agyModelHint.textContent = override
    ? `当前热覆盖：${override}（.env 默认：${agyModelDefault || "-"}），切换后下轮对话生效。`
    : `当前跟随 .env 默认（${agyModelDefault || "-"}），切换后无需重启即可热生效。`;

  if (syncForms || !agyModelDirty) {
    if (!override) {
      agyModelPreset.value = "";
      agyModelCustom.value = "";
    } else if (AGY_PRESET_MODELS.has(override)) {
      agyModelPreset.value = override;
      agyModelCustom.value = override;
    } else {
      agyModelPreset.value = "__custom__";
      agyModelCustom.value = override;
    }
    agyModelDirty = false;
  }
  updateAgyControls();
}

agyModelPreset.addEventListener("change", () => {
  agyModelDirty = true;
  if (agyModelPreset.value === "__custom__") {
    return;
  }
  agyModelCustom.value = agyModelPreset.value;
});

agyModelCustom.addEventListener("input", () => {
  agyModelDirty = true;
  const val = agyModelCustom.value.trim();
  if (!val) {
    agyModelPreset.value = "";
  } else if (AGY_PRESET_MODELS.has(val)) {
    agyModelPreset.value = val;
  } else {
    agyModelPreset.value = "__custom__";
  }
});

async function submitAgyModel(payload, successLabel) {
  if (!authenticated || !agyEnabledState || agyBusy) return;
  const generation = authGeneration;
  agyBusy = true;
  updateAgyControls();
  agyModelMsg.className = "msg";
  agyModelMsg.textContent = "正在保存模型配置...";
  try {
    const res = await adminFetch("/api/agy/model", {
      method: "POST",
      body: JSON.stringify(payload),
    });
    if (generation !== authGeneration) return;
    const body = await res.json();
    if (generation !== authGeneration) return;
    if (!res.ok) {
      agyModelMsg.className = "msg err";
      agyModelMsg.textContent = `保存失败：${body.error || "未知错误"}`;
      return;
    }
    agyModelDirty = false;
    agyModelMsg.className = "msg ok";
    agyModelMsg.textContent = `${successLabel}：${body.agy_model || "-"}`;
    renderAgyControls({ ...body, agy_enabled: true }, true);
    loadStatus(false);
  } catch (error) {
    if (generation !== authGeneration) return;
    agyModelMsg.className = "msg err";
    agyModelMsg.textContent = "保存失败，请重试。";
  } finally {
    if (generation === authGeneration) {
      agyBusy = false;
      updateAgyControls();
    }
  }
}

agyModelSaveBtn.addEventListener("click", () => {
  const typed = agyModelCustom.value.trim();
  const selected = agyModelPreset.value === "__custom__" ? typed : (typed || agyModelPreset.value);
  if (!selected) {
    return submitAgyModel({ reset: true }, "已恢复默认 AGY 模型");
  }
  return submitAgyModel({ model: selected }, "已热切换 AGY 模型");
});

agyModelResetBtn.addEventListener("click", () => submitAgyModel({ reset: true }, "已恢复默认 AGY 模型"));

agyCircuitResetBtn.addEventListener("click", async () => {
  if (!authenticated || !agyEnabledState || agyBusy) return;
  const generation = authGeneration;
  agyBusy = true;
  updateAgyControls();
  agyModelMsg.className = "msg";
  agyModelMsg.textContent = "正在解除熔断...";
  try {
    const res = await adminFetch("/api/agy/reset-circuit", {
      method: "POST",
      body: JSON.stringify({}),
    });
    if (generation !== authGeneration) return;
    const body = await res.json();
    if (generation !== authGeneration) return;
    if (!res.ok) {
      agyModelMsg.className = "msg err";
      agyModelMsg.textContent = `操作失败：${body.error || "未知错误"}`;
      return;
    }
    agyModelMsg.className = "msg ok";
    agyModelMsg.textContent = "已解除 AGY 熔断退避。";
    renderAgyControls({ agy_enabled: true, agy_model_default: agyModelDefault, agy_model_override: agyModelOverride, agy_circuit: body.agy_circuit }, false);
    loadStatus(false);
  } catch (error) {
    if (generation !== authGeneration) return;
    agyModelMsg.className = "msg err";
    agyModelMsg.textContent = "操作失败，请重试。";
  } finally {
    if (generation === authGeneration) {
      agyBusy = false;
      updateAgyControls();
    }
  }
});

let mediaToolsBusy = false;
const mediaToolsEdits = new Set();
let mediaToolsLastServer = null;
const MEDIA_DEFAULT_HINT = "生图密钥与模型仅在 .env 中配置（上限填 0 表示禁止生图，冷却填 0 表示无冷却）。";
const mediaQuotaBadge = document.getElementById("mediaQuotaBadge");
const bilibiliEnabledInput = document.getElementById("bilibiliEnabledInput");
const bilibiliCoverVisionInput = document.getElementById("bilibiliCoverVisionInput");
const imageGenEnabledInput = document.getElementById("imageGenEnabledInput");
const imageGenScopeSelect = document.getElementById("imageGenScopeSelect");
const imageGenGlobalLimitInput = document.getElementById("imageGenGlobalLimitInput");
const imageGenGroupLimitInput = document.getElementById("imageGenGroupLimitInput");
const imageGenCooldownInput = document.getElementById("imageGenCooldownInput");
const mediaToolsHint = document.getElementById("mediaToolsHint");
const saveMediaToolsBtn = document.getElementById("saveMediaToolsBtn");
const mediaToolsMsg = document.getElementById("mediaToolsMsg");
const mediaToolFieldMap = [
  ["bilibili_enabled", bilibiliEnabledInput, "bool"],
  ["bilibili_cover_vision_enabled", bilibiliCoverVisionInput, "bool"],
  ["image_gen_enabled", imageGenEnabledInput, "bool"],
  ["image_gen_scope", imageGenScopeSelect, "scope"],
  ["image_gen_global_daily_limit", imageGenGlobalLimitInput, "int"],
  ["image_gen_group_daily_limit", imageGenGroupLimitInput, "int"],
  ["image_gen_user_cooldown_sec", imageGenCooldownInput, "float"],
];
const mediaToolControls = [
  bilibiliEnabledInput,
  bilibiliCoverVisionInput,
  imageGenEnabledInput,
  imageGenScopeSelect,
  imageGenGlobalLimitInput,
  imageGenGroupLimitInput,
  imageGenCooldownInput,
  saveMediaToolsBtn,
];

function updateMediaToolsControls() {
  const disabled = !authenticated || mediaToolsBusy;
  for (const control of mediaToolControls) control.disabled = disabled;
}

function clearMediaToolsControls() {
  mediaToolsBusy = false;
  mediaToolsEdits.clear();
  mediaToolsLastServer = null;
  bilibiliEnabledInput.checked = false;
  bilibiliCoverVisionInput.checked = false;
  imageGenEnabledInput.checked = false;
  imageGenScopeSelect.value = "group_opt_in";
  imageGenGlobalLimitInput.value = "";
  imageGenGroupLimitInput.value = "";
  imageGenCooldownInput.value = "";
  mediaQuotaBadge.className = "badge";
  mediaQuotaBadge.textContent = "今日生图 —";
  mediaToolsHint.textContent = MEDIA_DEFAULT_HINT;
  mediaToolsMsg.className = "msg";
  mediaToolsMsg.textContent = "";
  updateMediaToolsControls();
}

function renderMediaTools(data, forceReset = false) {
  const media = data.media_tools;
  const quota = data.image_gen_quota;
  if (quota && typeof quota === "object") {
    const used = Number.isFinite(Number(quota.global_used)) ? Number(quota.global_used) : 0;
    const limit = Number.isFinite(Number(quota.global_limit)) ? Number(quota.global_limit) : 0;
    const busy = Number(quota.in_flight) > 0 ? " · 绘制中" : "";
    mediaQuotaBadge.textContent = `今日生图 ${used}/${limit}${busy}`;
    mediaQuotaBadge.className = "badge" + (limit > 0 && used >= limit ? " badge-warn" : used > 0 ? " badge-ok" : "");
  } else {
    mediaQuotaBadge.className = "badge";
    mediaQuotaBadge.textContent = "今日生图 —";
  }
  if (media && typeof media === "object") {
    const provider = media.image_gen_provider || "openai";
    const statusText = media.image_gen_configured ? "已配置" : "未配置密钥或模型";
    mediaToolsHint.textContent = `当前生图协议：${provider}（${statusText}），密钥与模型仅在 .env 中配置（上限填 0 表示禁止生图，冷却填 0 表示无冷却）。`;
    const serverValues = {
      bilibili_enabled: media.bilibili_enabled !== false,
      bilibili_cover_vision_enabled: Boolean(media.bilibili_cover_vision_enabled),
      image_gen_enabled: Boolean(media.image_gen_enabled),
      image_gen_scope: media.image_gen_scope === "owner_only" ? "owner_only" : "group_opt_in",
      image_gen_global_daily_limit: String(media.image_gen_global_daily_limit ?? 20),
      image_gen_group_daily_limit: String(media.image_gen_group_daily_limit ?? 5),
      image_gen_user_cooldown_sec: String(media.image_gen_user_cooldown_sec ?? 60),
    };
    const isInitial = mediaToolsLastServer === null;
    mediaToolsLastServer = serverValues;
    if (forceReset || isInitial) mediaToolsEdits.clear();
    for (const [key, input, kind] of mediaToolFieldMap) {
      if (!forceReset && !isInitial && mediaToolsEdits.has(key)) continue;
      if (kind === "bool") input.checked = serverValues[key];
      else input.value = serverValues[key];
    }
  }
  updateMediaToolsControls();
}

for (const [key, input] of mediaToolFieldMap) {
  input.addEventListener("change", () => { mediaToolsEdits.add(key); });
  input.addEventListener("input", () => { mediaToolsEdits.add(key); });
}

function readMediaFieldValue(key, input, kind) {
  if (kind === "bool") return { ok: true, value: Boolean(input.checked) };
  if (kind === "scope") return { ok: true, value: input.value };
  const raw = String(input.value ?? "").trim();
  if (!raw) {
    if (key === "image_gen_global_daily_limit") return { ok: false, error: "全局每日上限不能为空（0 表示禁止生图）。" };
    if (key === "image_gen_group_daily_limit") return { ok: false, error: "单群每日上限不能为空（0 表示禁止生图）。" };
    return { ok: false, error: "单人冷却不能为空（0 表示无冷却）。" };
  }
  const num = Number(raw);
  if (key === "image_gen_global_daily_limit") {
    return Number.isInteger(num) && num >= 0 && num <= 500
      ? { ok: true, value: num }
      : { ok: false, error: "全局每日上限需为 0 到 500 的整数。" };
  }
  if (key === "image_gen_group_daily_limit") {
    return Number.isInteger(num) && num >= 0 && num <= 200
      ? { ok: true, value: num }
      : { ok: false, error: "单群每日上限需为 0 到 200 的整数。" };
  }
  return Number.isFinite(num) && num >= 0 && num <= 86400
    ? { ok: true, value: num }
    : { ok: false, error: "单人冷却需为 0 到 86400 秒。" };
}

saveMediaToolsBtn.addEventListener("click", async () => {
  if (!authenticated || mediaToolsBusy) return;
  const patch = {};
  for (const [key, input, kind] of mediaToolFieldMap) {
    const edited = mediaToolsEdits.has(key);
    const server = mediaToolsLastServer ? mediaToolsLastServer[key] : undefined;
    const currentRaw = kind === "bool" ? Boolean(input.checked) : String(input.value ?? "").trim();
    const changed = edited || (server !== undefined && currentRaw !== server);
    if (!changed) continue;
    if (input.validity?.valid === false) {
      input.reportValidity();
      return;
    }
    const parsed = readMediaFieldValue(key, input, kind);
    if (!parsed.ok) {
      mediaToolsMsg.className = "msg err";
      mediaToolsMsg.textContent = parsed.error;
      return;
    }
    patch[key] = parsed.value;
  }
  if (!Object.keys(patch).length) {
    mediaToolsMsg.className = "msg";
    mediaToolsMsg.textContent = "媒体扩展设置未发生变化。";
    return;
  }
  const generation = authGeneration;
  mediaToolsBusy = true;
  updateMediaToolsControls();
  mediaToolsMsg.className = "msg";
  mediaToolsMsg.textContent = "正在保存媒体扩展设置…";
  try {
    const res = await adminFetch("/api/media-tools", {
      method: "POST",
      body: JSON.stringify(patch),
    });
    if (generation !== authGeneration) return;
    const body = await res.json();
    if (generation !== authGeneration) return;
    if (!res.ok) {
      mediaToolsMsg.className = "msg err";
      mediaToolsMsg.textContent = `保存失败：${body.error || "未知错误"}`;
      return;
    }
    statusRequest?.abort();
    statusRequest = null;
    for (const key of Object.keys(patch)) mediaToolsEdits.delete(key);
    renderMediaTools(body, false);
    mediaToolsMsg.className = "msg ok";
    mediaToolsMsg.textContent = "媒体扩展设置已保存并立即生效。";
  } catch {
    if (generation !== authGeneration) return;
    mediaToolsMsg.className = "msg err";
    mediaToolsMsg.textContent = "保存失败，请重试。";
  } finally {
    if (generation === authGeneration) {
      mediaToolsBusy = false;
      updateMediaToolsControls();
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
  const circuitTag = data.agy_circuit?.open ? " · 熔断中" : "";
  const agyLabel = data.agy_enabled ? ` + AGY (${data.agy_model || "agy"}${circuitTag})` : "";
  document.getElementById("llmInfo").textContent = `${data.llm_provider} / ${data.llm_model}${agyLabel} · ${chatLabel}`;
  renderAgyControls(data, syncForms);
  renderMediaTools(data, false);
  if (data.llm_overview) syncLLMDashboard(data.llm_overview, s.connected && s.authorized ? s.account_id : null);
  document.getElementById("queueInfo").textContent =
    `${data.worker.busy ? 1 : 0} 运行 / ${data.worker.pending} 等待（上限 ${data.worker.max_pending}）`;

  if (syncForms || acctChanged) {
    lastSavedMode = data.current_mode || "text";
    selectModeUI(lastSavedMode);
    const pct = Math.round((data.occasional_voice_prob ?? 0.25) * 100);
    probRange.value = String(pct);
    probLabel.textContent = pct + "%";
    voiceLangSelect.value = data.voice_language || "same";
    lastSavedMultiBubble = Boolean(data.multi_bubble_enabled);
    multiBubbleInput.checked = lastSavedMultiBubble;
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
  somaDashboard.syncAccount(account);
  const memories = data.memories || [];
  if (memoryAccount !== account || syncForms || JSON.stringify(visibleMemories) !== JSON.stringify(memories)) {
    if (memoryAccount !== account) expandedMemory = null;
    memoryAccount = account;
    renderMemoryRows(memories);
  }
  if (expandedMemory && expandedMemory.summary !== memorySummary(expandedMemory)) {
    refreshMemory(expandedMemory);
  }
  renderLongMemorySummary(data.long_memory || data.long_memory_summary || {}, [
    ...(data.allowed_private_qq || []).map(id => "private:" + id),
    ...(data.allowed_group_ids || []).map(id => "group:" + id),
  ], syncForms);
  if (authenticated && syncForms) {
    refreshVoiceMediaStatus();
    refreshMemoryBackups();
    if (typeof refreshDialoguePanel === "function") refreshDialoguePanel(true);
  }
  if (authenticated) {
    proactiveDashboard.refresh(account, syncForms);
    opsDashboard.refresh(account, syncForms);
  } else {
    opsDashboard.clear();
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
    ], ["时间", "会话", "类型", "内容 / 路径"]));
    document.getElementById("demoSentBody").replaceChildren(...(rows.length
      ? rows : [emptyRow(4, "暂无模拟发送记录")]));
  }
}

document.getElementById("refreshBtn").addEventListener("click", () => {
  clearTimeout(tokenTimer);
  rejectedToken = null;
  loadStatus(true);
});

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
  statusRequest?.abort();
  clearStickerPreviews();
  somaDashboard.clear();
});
window.addEventListener("pageshow", event => {
  scheduleRailScrollSync();
  if (event.persisted && !syncSharedLogout()) loadStatus(true);
});
if (typeof document.addEventListener === "function") {
  document.addEventListener("visibilitychange", () => {
    if (!document.hidden) loadStatus(false, true);
  });
}

showUnauthenticated(tokenInput.value ? "正在验证管理 Token。" : "请输入管理 Token 查看运行状态。");
scheduleRailScrollSync();
loadStatus(true);
