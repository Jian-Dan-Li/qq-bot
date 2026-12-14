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
  const agyLabel = data.agy_enabled ? ` + AGY (${data.agy_model || "agy"})` : "";
  document.getElementById("llmInfo").textContent = `${data.llm_provider} / ${data.llm_model}${agyLabel} · ${chatLabel}`;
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
  renderLongMemorySummary(data, syncForms);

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
