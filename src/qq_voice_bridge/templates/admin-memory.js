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
    memoryRows.push(tableRow([session, actions, m.last_timestamp, m.last_preview],
      ["会话 / 账号", "对话记忆", "最后活跃", "最近预览"]));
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
    if (button.closest && button.closest("#longMemoryPanel")) continue;
    button.disabled = !authenticated || Boolean(memoryRequest);
  }
  if (typeof updateLongMemoryControls === "function") updateLongMemoryControls();
  if (typeof updateMemoryBackupControls === "function") updateMemoryBackupControls();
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
  if (!memoryAccount) return;
  if (window.confirm(`确认清空当前活跃账号 ${memoryAccount} 的全部对话记忆？`)) {
    clearMemory({ scope: "all", confirm: true }, `当前账号 ${memoryAccount}`);
  }
});

const lmNode = suffix => document.getElementById("longMemory" + suffix);
const lmList = lmNode("List");
const lmChat = lmNode("ChatSelect");
const lmCategory = lmNode("CategorySelect");
const lmKind = lmNode("KindSelect");
const lmInput = lmNode("Input");
const lmPinned = lmNode("PinnedInput");
const lmAdd = document.getElementById("addLongMemoryBtn");
const lmRefresh = document.getElementById("refreshLongMemoryBtn");
const lmMore = document.getElementById("loadMoreLongMemoryBtn");
const lmApply = document.getElementById("applyLongMemoryFilters");
const lmFilters = {
  status: lmNode("StatusFilter"), chat_key: lmNode("ChatFilter"), subject_id: lmNode("SubjectFilter"),
  category: lmNode("CategoryFilter"), kind: lmNode("KindFilter"), since_hours: lmNode("TimeFilter"),
  search: lmNode("Search"),
};
const lmCategories = { fact: "常规事实", member: "群友印象", slang: "群梗", moment: "群聊趣事" };
const lmKinds = { preference: "长期偏好", fact: "个人事实", temporary_state: "临时状态", recent_event: "近期事件", todo: "待办" };
const lmStatuses = {
  active: "活跃", conflict: "冲突", duplicate: "重复", expired: "过期",
  archived: "归档", pending: "待确认", superseded: "已替代",
};
const lmSources = { manual: "手动", auto: "自动", extract: "自动提取", rule: "规则", command: "指令" };
const lmCounters = {
  recall_queries: "召回请求", recall_hits: "召回命中", recall_skipped: "话题跳过",
  injected_facts: "注入条数", estimated_injected_tokens: "估算注入 Token",
};
let lmRequest = null;
let lmSignature = "";
let lmAccount = null;
let lmChatKeys = [];
let lmFacts = [];
let lmQuery = {};
let lmCursor = null;
let lmEditing = null;

function lmOptions(select, options, fallback = "") {
  const previous = select.value;
  select.replaceChildren(...Object.entries(options).map(([value, text]) => {
    const option = element("option", "", text);
    option.value = value;
    return option;
  }));
  select.value = Object.hasOwn(options, previous) ? previous : fallback;
}

lmOptions(lmCategory, lmCategories, "fact");
lmOptions(lmKind, lmKinds, "fact");
lmOptions(lmFilters.category, { "": "全部分类", ...lmCategories });
lmOptions(lmFilters.kind, { "": "全部类型", ...lmKinds });

function updateLongMemoryControls() {
  const ready = Boolean(authenticated && memoryAccount && !lmRequest);
  const chat = String(lmChat.value || "");
  const group = chat.startsWith("group:");
  if (!group) lmCategory.value = "fact";
  for (const control of [lmRefresh, lmApply, ...Object.values(lmFilters)]) control.disabled = !ready;
  lmChat.disabled = !ready || !lmChatKeys.length;
  lmCategory.disabled = !ready || !group;
  for (const control of [lmInput, lmKind, lmPinned, lmAdd]) control.disabled = !ready || !chat;
  for (const control of lmList.querySelectorAll?.("button, input, select, textarea") || []) {
    control.disabled = !ready;
  }
  lmMore.hidden = lmCursor === null;
  lmMore.disabled = !ready || lmCursor === null;
}

function lmMessage(text, type = "") {
  const node = lmNode("Msg");
  node.className = type ? "msg " + type : "msg";
  node.textContent = text;
}

function renderLongMemoryStats(counts, telemetry) {
  if (telemetry) {
    lmNode("Stats").replaceChildren(...Object.entries(lmCounters).map(([key, label]) => {
      const row = element("div");
      row.append(element("dt", "meta", label), element("dd", "", String(telemetry[key] || 0)));
      return row;
    }));
  }
  if (counts) {
    lmNode("StatusCounts").replaceChildren(...["conflict", "duplicate", "expired"].map(status =>
      element("span", "badge long-memory-status-" + status, lmStatuses[status] + " " + (counts[status] || 0))
    ));
  }
}

function clearLongMemoryUI() {
  lmRequest?.controller.abort();
  lmRequest = null;
  lmSignature = "";
  lmAccount = null;
  lmChatKeys = [];
  lmQuery = {};
  lmCursor = null;
  lmEditing = null;
  lmFacts = [];
  lmChat.replaceChildren();
  lmChat.value = "";
  lmOptions(lmFilters.chat_key, { "": "全部会话" });
  for (const [key, control] of Object.entries(lmFilters)) control.value = key === "status" ? "all" : "";
  lmKind.value = "fact";
  lmPinned.checked = false;
  lmInput.value = "";
  lmMessage("");
  renderLongMemoryStats({}, {});
  renderLongMemoryFacts();
}

function lmExpiry(fact) {
  if (fact.status === "expired") return "已过期";
  if (fact.expires_at == null) return "长期有效";
  return shortTime(new Date(fact.expires_at * 1000).toISOString()) + " 到期";
}

function lmField(parent, name, control, className = "") {
  const label = element("label", className, name);
  label.append(control);
  parent.append(label);
}

function lmEditor(fact) {
  const panel = element("form", "long-memory-editor");
  panel.setAttribute("aria-label", "编辑记忆");
  const content = element("textarea");
  content.maxLength = 160;
  content.rows = 3;
  content.required = true;
  content.value = fact.content;
  lmField(panel, "正文", content, "long-memory-editor-content");
  const category = element("select");
  lmOptions(category, fact.chat_key.startsWith("private:") ? { fact: "常规事实" } : lmCategories, fact.category);
  lmField(panel, "分类", category);
  const kind = element("select");
  lmOptions(kind, lmKinds, fact.kind || "fact");
  lmField(panel, "类型", kind);
  const expiry = element("input");
  expiry.type = "datetime-local";
  if (fact.expires_at) {
    const date = new Date(fact.expires_at * 1000);
    expiry.value = new Date(date.getTime() - date.getTimezoneOffset() * 60000).toISOString().slice(0, 16);
  }
  const initialExpiry = expiry.value || "";
  lmField(panel, "有效期（留空为长期）", expiry);
  const retention = element("select");
  lmOptions(retention, { normal: "普通保留", permanent: "长期保留" }, fact.retention || "normal");
  lmField(panel, "保留方式", retention);
  const actions = element("div", "row long-memory-actions");
  const save = element("button", "small", "保存修改");
  save.type = "submit";
  actions.append(save, actionButton("secondary small", "取消", () => {
    lmEditing = null;
    renderLongMemoryFacts();
  }));
  panel.append(actions);
  panel.addEventListener("submit", event => {
    event.preventDefault();
    const changes = { content: content.value.trim(), category: category.value, kind: kind.value, retention: retention.value };
    if ((expiry.value || "") !== initialExpiry) {
      changes.expires_at = expiry.value ? new Date(expiry.value).getTime() / 1000 : null;
    }
    return mutateLongMemory("update", fact, changes);
  });
  return panel;
}

function lmActions(fact, status, merged) {
  const actions = element("div", "row long-memory-actions");
  if (!merged && status !== "superseded") {
    actions.append(actionButton("secondary small", "编辑", () => {
      lmEditing = fact.id;
      renderLongMemoryFacts();
      lmList.querySelector?.("textarea")?.focus();
    }));
    actions.append(actionButton("secondary small", fact.pinned ? "取消置顶" : "置顶",
      () => mutateLongMemory("pin", fact, { pinned: !fact.pinned })));
    if (status === "archived" || status === "expired") {
      actions.append(actionButton("secondary small", "恢复", () => mutateLongMemory("restore", fact)));
    } else if (status !== "conflict") {
      actions.append(actionButton("secondary small", "归档", () => mutateLongMemory("archive", fact)));
    }
    if (status === "conflict") {
      actions.append(actionButton("secondary small", "采用此条", () => {
        if (window.confirm("采用此条记忆并替代同组冲突条目？")) return mutateLongMemory("resolve-conflict", fact);
      }));
    }
    if (status === "duplicate" && fact.merge_available) {
      actions.append(actionButton("secondary small", "合并重复", () => {
        if (window.confirm("将此条记忆与匹配条目合并？")) return mutateLongMemory("merge-duplicate", fact);
      }));
    }
  }
  actions.append(actionButton("danger small", "删除", () => {
    if (window.confirm("确认删除这条长期记忆？")) return mutateLongMemory("delete", fact);
  }));
  return actions;
}

function renderLongMemoryFacts() {
  lmNode("CountMeta").textContent = "显示 " + lmFacts.length + " 条";
  const nodes = lmFacts.map(fact => {
    const item = element("article", "long-memory-item");
    const head = element("div", "row long-memory-head");
    const status = Object.hasOwn(lmStatuses, fact.status) ? fact.status : "active";
    const merged = status === "duplicate" && !fact.merge_available;
    head.append(element("span", "badge", lmKinds[fact.kind] || "个人事实"),
      element("span", "badge long-memory-status-" + status, merged ? "已合并" : lmStatuses[status]));
    if (fact.pinned) head.append(element("span", "badge badge-ok", "已置顶"));
    head.append(element("time", "meta", shortTime(fact.updated_at)));
    const meta = [
      lmSources[fact.source_type || fact.source] || "自动", lmCategories[fact.category] || "常规事实", fact.chat_key,
      fact.subject_id ? "主体 " + fact.subject_id : "主体未标注",
      "重要性 " + (Number.isFinite(fact.importance) ? fact.importance.toFixed(2) : "—"), lmExpiry(fact),
    ];
    const info = element("div", "row long-memory-meta");
    info.append(...meta.map(label => element("span", "meta", label)));
    item.append(head, element("p", "memory-content", fact.content), info,
      lmEditing === fact.id ? lmEditor(fact) : lmActions(fact, status, merged));
    return item;
  });
  lmList.replaceChildren(...(nodes.length ? nodes : [element(
    "div", "meta", memoryAccount ? "没有符合筛选条件的记忆。" : "在线授权后可查看长期记忆。",
  )]));
  updateLongMemoryControls();
  scheduleRailScrollSync();
}

function renderLongMemorySummary(summary, accountOptions, forceLoad = false) {
  if (lmAccount !== memoryAccount) clearLongMemoryUI();
  lmAccount = memoryAccount;
  if (!memoryAccount) return;

  const keys = [...new Set([
    ...accountOptions, ...(summary.chats || []).map(item => item.chat_key),
  ].filter(key => typeof key === "string" && key))];
  if (JSON.stringify(keys) !== JSON.stringify(lmChatKeys)) {
    lmChatKeys = keys;
    const options = Object.fromEntries(keys.map(key => [key, key]));
    lmOptions(lmChat, options, keys[0] || "");
    lmOptions(lmFilters.chat_key, { "": "全部会话", ...options });
  }
  renderLongMemoryStats(Object.keys(lmQuery).length ? null : (summary.counts || {}), summary.telemetry || {});
  const sig = JSON.stringify([summary.total_facts, summary.chats, summary.counts]);
  if (!Number(summary.total_facts || 0) && !lmRequest && !lmEditing) {
    lmSignature = sig;
    lmFacts = [];
    lmCursor = null;
    renderLongMemoryFacts();
  } else if (!lmEditing && (forceLoad || sig !== lmSignature)) {
    loadLongMemoryFacts({ signature: sig });
  }
  updateLongMemoryControls();
}

function startLongMemoryRequest() {
  if (!authenticated || !memoryAccount || lmRequest) return null;
  const account = memoryAccount;
  const generation = authGeneration;
  const controller = new AbortController();
  const request = {
    controller, account,
    current: () => authGeneration === generation && memoryAccount === account
      && lmRequest === request && !controller.signal.aborted,
    options: { signal: controller.signal, headers: { "X-Memory-Account": account } },
  };
  lmRequest = request;
  updateLongMemoryControls();
  return request;
}

function endLongMemoryRequest(request) {
  if (lmRequest === request) {
    lmRequest = null;
    updateLongMemoryControls();
  }
}

async function loadLongMemoryFacts({ more = false, signature = "" } = {}) {
  if (more && lmCursor === null) return;
  const request = startLongMemoryRequest();
  if (!request) return;
  const query = { ...lmQuery };
  if (more) query.cursor = lmCursor;
  const params = Object.entries(query).map(([key, value]) =>
    encodeURIComponent(key) + "=" + encodeURIComponent(value)
  ).join("&");
  try {
    const res = await adminFetch("/api/long-memory" + (params ? "?" + params : ""), request.options);
    if (!request.current()) return;
    const body = await res.json();
    if (!request.current()) return;
    if (!res.ok) throw new Error(body.error || "请重试。");
    if (body.account_id && body.account_id !== request.account) return;
    if (signature) lmSignature = signature;
    const page = Array.isArray(body.facts) ? body.facts : [];
    const unique = new Map((more ? lmFacts : []).map(fact => [String(fact.id), fact]));
    for (const fact of page) unique.set(String(fact.id), fact);
    lmFacts = [...unique.values()];
    lmCursor = body.next_cursor ?? null;
    if (!more) lmEditing = null;
    renderLongMemoryStats(body.counts, body.telemetry);
    renderLongMemoryFacts();
  } catch (error) {
    if (request.current() && error.name !== "AbortError") lmMessage("加载长期记忆失败：" + error.message, "err");
  } finally {
    endLongMemoryRequest(request);
  }
}

async function mutateLongMemory(action, fact, changes = {}) {
  const request = startLongMemoryRequest();
  if (!request) return;
  lmMessage("正在保存操作…");
  let refresh = false;
  try {
    const payload = fact ? { id: fact.id, revision: fact.revision, ...changes } : changes;
    const res = await adminFetch("/api/long-memory/" + action, {
      ...request.options, method: "POST", body: JSON.stringify(payload),
    });
    if (!request.current()) return;
    const body = await res.json();
    if (!request.current()) return;
    if (res.status === 409) {
      lmMessage("记忆版本已变化，正在刷新列表。请核对后重试。", "err");
      refresh = true;
    } else if (!res.ok) {
      lmMessage(body.error || "操作失败，请重试。", "err");
      refresh = res.status === 404;
    } else {
      lmMessage("操作已保存。", "ok");
      if (action === "add") lmInput.value = "";
      refresh = true;
    }
  } catch (error) {
    if (request.current() && error.name !== "AbortError") lmMessage("操作失败，请重试。", "err");
  } finally {
    if (refresh && request.current()) {
      lmEditing = null;
      endLongMemoryRequest(request);
      await loadLongMemoryFacts();
    } else {
      endLongMemoryRequest(request);
    }
  }
}

lmNode("Filters").addEventListener("submit", event => {
  event.preventDefault();
  if (lmRequest) return;
  lmQuery = {};
  for (const [key, control] of Object.entries(lmFilters)) {
    const value = String(control.value || "").trim();
    if (value && !(key === "status" && value === "all")) lmQuery[key] = value;
  }
  lmMessage("");
  return loadLongMemoryFacts();
});
lmRefresh.addEventListener("click", () => {
  lmMessage("");
  return loadLongMemoryFacts();
});
lmMore.addEventListener("click", () => loadLongMemoryFacts({ more: true }));
lmChat.addEventListener("change", updateLongMemoryControls);
lmAdd.addEventListener("click", () => {
  const chatKey = lmChat.value;
  const content = lmInput.value.trim();
  if (!chatKey || !content) {
    lmMessage("请选择会话并填写正文。", "err");
    return;
  }
  const category = chatKey.startsWith("group:") ? (lmCategory.value || "fact") : "fact";
  const pinned = Boolean(lmPinned.checked);
  return mutateLongMemory("add", null, {
    chat_key: chatKey, content, category, kind: lmKind.value || "fact",
    pinned, retention: pinned ? "permanent" : "normal",
  });
});

const memoryBackupDetails = document.getElementById("memoryBackupDetails");
const memoryBackupRows = document.getElementById("memoryBackupRows");
const memoryBackupPolicyForm = document.getElementById("memoryBackupPolicyForm");
const memoryBackupKeepCount = document.getElementById("memoryBackupKeepCount");
const memoryBackupMaxAgeDays = document.getElementById("memoryBackupMaxAgeDays");
const saveMemoryBackupPolicyBtn = document.getElementById("saveMemoryBackupPolicyBtn");
const refreshMemoryBackupsBtn = document.getElementById("refreshMemoryBackupsBtn");
const memoryBackupSafetyNote = document.getElementById("memoryBackupSafetyNote");
const memoryBackupMsg = document.getElementById("memoryBackupMsg");
const MEMORY_BACKUP_DEFAULT_NOTE = "代码版本回滚只切换程序版本。用户数据恢复会替换记忆数据库，并重新应用同目录保留的隐私删除记录。";
let memoryBackupRequest = null;
let memoryBackupBusy = false;
let memoryBackupLoaded = false;

function formatMemoryBackupTime(value) {
  const raw = String(value || "").trim();
  if (!raw) return "—";
  return raw.replace("T", " ").replace(/\.\d+/, "").replace(/Z$/, " UTC");
}

function formatMemoryBackupSize(value) {
  const bytes = Number(value);
  if (!Number.isFinite(bytes) || bytes <= 0) return "—";
  if (bytes < 1024) return Math.round(bytes) + " B";
  if (bytes < 1024 * 1024) return (bytes / 1024).toFixed(1) + " KiB";
  if (bytes < 1024 * 1024 * 1024) return (bytes / 1024 / 1024).toFixed(1) + " MiB";
  return (bytes / 1024 / 1024 / 1024).toFixed(2) + " GiB";
}

function updateMemoryBackupControls() {
  const disabled = !authenticated || memoryBackupBusy;
  refreshMemoryBackupsBtn.disabled = disabled;
  const policyDisabled = disabled || !memoryBackupLoaded;
  memoryBackupKeepCount.disabled = policyDisabled;
  memoryBackupMaxAgeDays.disabled = policyDisabled;
  saveMemoryBackupPolicyBtn.disabled = policyDisabled;
}

function renderMemoryBackups(data) {
  const payload = data && typeof data === "object" ? data : {};
  const backups = Array.isArray(payload.backups) ? payload.backups : [];
  const rows = backups.map(backup => {
    const verified = Boolean(backup && backup.verified);
    const status = element("span", verified ? "badge badge-ok" : "badge badge-warn", verified ? "已校验" : "未校验");
    const row = tableRow([
      element("span", "memory-backup-name", String(backup?.name ?? "—")),
      formatMemoryBackupTime(backup?.created_at),
      formatMemoryBackupSize(backup?.size_bytes),
      status,
    ]);
    const labels = ["备份名", "时间", "大小", "校验状态"];
    Array.from(row.children || []).forEach((cell, idx) => cell.setAttribute?.("data-label", labels[idx] || ""));
    return row;
  });
  memoryBackupRows.replaceChildren(...(rows.length ? rows : [emptyRow(4, "暂无备份记录")]));
  const policy = payload.policy && typeof payload.policy === "object" ? payload.policy : {};
  if (policy.keep_count !== undefined && policy.keep_count !== null) {
    memoryBackupKeepCount.value = String(policy.keep_count);
  }
  if (policy.max_age_days !== undefined && policy.max_age_days !== null) {
    memoryBackupMaxAgeDays.value = String(policy.max_age_days);
  }
  memoryBackupSafetyNote.textContent = payload.safety_note || MEMORY_BACKUP_DEFAULT_NOTE;
  memoryBackupLoaded = true;
  updateMemoryBackupControls();
}

function clearMemoryBackupUI() {
  memoryBackupDetails.open = false;
  memoryBackupRequest?.abort();
  memoryBackupRequest = null;
  memoryBackupBusy = false;
  memoryBackupLoaded = false;
  memoryBackupRows.replaceChildren(emptyRow(4, "暂无备份记录"));
  memoryBackupKeepCount.value = "";
  memoryBackupMaxAgeDays.value = "";
  memoryBackupSafetyNote.textContent = MEMORY_BACKUP_DEFAULT_NOTE;
  memoryBackupMsg.className = "msg";
  memoryBackupMsg.textContent = "";
  updateMemoryBackupControls();
}

async function refreshMemoryBackups({ notify = false } = {}) {
  if (!authenticated || memoryBackupBusy) return;
  const generation = authGeneration;
  const controller = new AbortController();
  memoryBackupRequest = controller;
  memoryBackupBusy = true;
  updateMemoryBackupControls();
  if (notify) {
    memoryBackupMsg.className = "msg";
    memoryBackupMsg.textContent = "正在读取备份列表…";
  }
  const current = () => generation === authGeneration
    && memoryBackupRequest === controller && !controller.signal.aborted;
  try {
    const res = await adminFetch("/api/long-memory/backups", { signal: controller.signal });
    if (!current()) return;
    if (res.status === 401 || res.status === 403) return;
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const data = await res.json();
    if (!current()) return;
    renderMemoryBackups(data);
    if (notify) {
      memoryBackupMsg.className = "msg ok";
      memoryBackupMsg.textContent = "备份列表已刷新。";
    }
  } catch (error) {
    if (!current() || error.name === "AbortError") return;
    memoryBackupMsg.className = "msg err";
    memoryBackupMsg.textContent = "暂时无法读取备份列表，请稍后重试。";
  } finally {
    if (memoryBackupRequest === controller) memoryBackupRequest = null;
    if (generation === authGeneration) {
      memoryBackupBusy = false;
      updateMemoryBackupControls();
    }
  }
}

function readMemoryBackupInteger(input, label, min, max) {
  if (input.validity?.valid === false) {
    input.reportValidity?.();
    throw new Error(`${label}设置无效。`);
  }
  const raw = String(input.value ?? "").trim();
  if (!/^\d+$/.test(raw)) throw new Error(`${label}需为非负整数。`);
  const value = Number(raw);
  if (!Number.isSafeInteger(value) || value < min || value > max) {
    throw new Error(`${label}需在 ${min} 到 ${max} 之间。`);
  }
  return value;
}

async function saveMemoryBackupPolicy(event) {
  event?.preventDefault?.();
  if (!authenticated || memoryBackupBusy || !memoryBackupLoaded) return;
  let payload;
  try {
    payload = {
      keep_count: readMemoryBackupInteger(memoryBackupKeepCount, "保留份数", 1, 20),
      max_age_days: readMemoryBackupInteger(memoryBackupMaxAgeDays, "最长保留天数", 0, 3650),
    };
  } catch (error) {
    memoryBackupMsg.className = "msg err";
    memoryBackupMsg.textContent = error.message;
    return;
  }
  const generation = authGeneration;
  const controller = new AbortController();
  memoryBackupRequest = controller;
  memoryBackupBusy = true;
  updateMemoryBackupControls();
  memoryBackupMsg.className = "msg";
  memoryBackupMsg.textContent = "正在保存备份保留策略…";
  const current = () => generation === authGeneration
    && memoryBackupRequest === controller && !controller.signal.aborted;
  try {
    const res = await adminFetch("/api/long-memory/backup-policy", {
      method: "POST",
      signal: controller.signal,
      body: JSON.stringify(payload),
    });
    if (!current()) return;
    const body = await res.json();
    if (!current()) return;
    if (!res.ok) {
      memoryBackupMsg.className = "msg err";
      memoryBackupMsg.textContent = `保存失败：${body.error || "请稍后重试。"}`;
      return;
    }
    const policy = body.policy && typeof body.policy === "object" ? body.policy : payload;
    memoryBackupKeepCount.value = String(policy.keep_count ?? payload.keep_count);
    memoryBackupMaxAgeDays.value = String(policy.max_age_days ?? payload.max_age_days);
    memoryBackupMsg.className = "msg ok";
    memoryBackupMsg.textContent = "备份保留策略已保存。";
  } catch (error) {
    if (!current() || error.name === "AbortError") return;
    memoryBackupMsg.className = "msg err";
    memoryBackupMsg.textContent = "保存失败，请重试。";
  } finally {
    if (memoryBackupRequest === controller) memoryBackupRequest = null;
    if (generation === authGeneration) {
      memoryBackupBusy = false;
      updateMemoryBackupControls();
    }
  }
}

memoryBackupPolicyForm.addEventListener("submit", saveMemoryBackupPolicy);
refreshMemoryBackupsBtn.addEventListener("click", () => refreshMemoryBackups({ notify: true }));
memoryBackupDetails.addEventListener("toggle", () => {
  if (memoryBackupDetails.open && authenticated && !memoryBackupLoaded && !memoryBackupBusy) refreshMemoryBackups();
});
updateMemoryBackupControls();
