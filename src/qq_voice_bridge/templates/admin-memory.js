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
    if (button.closest && button.closest("#longMemoryPanel")) continue;
    button.disabled = !authenticated || Boolean(memoryRequest);
  }
  if (typeof updateLongMemoryControls === "function") updateLongMemoryControls();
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

const longMemoryCountMeta = document.getElementById("longMemoryCountMeta");
const longMemoryChatSelect = document.getElementById("longMemoryChatSelect");
const longMemoryCategorySelect = document.getElementById("longMemoryCategorySelect");
const longMemoryInput = document.getElementById("longMemoryInput");
const addLongMemoryBtn = document.getElementById("addLongMemoryBtn");
const refreshLongMemoryBtn = document.getElementById("refreshLongMemoryBtn");
const longMemoryMsg = document.getElementById("longMemoryMsg");
const longMemoryList = document.getElementById("longMemoryList");
const LONG_MEMORY_CATEGORY_LABELS = {
  fact: "事实",
  member: "群友印象",
  slang: "群梗",
  moment: "群趣事",
};
let longMemoryBusy = false;
let longMemoryRequest = null;
let longMemorySummarySig = "";
let longMemoryAccount = null;
let longMemoryChatOptions = [];
let longMemoryFacts = [];

function updateLongMemoryControls() {
  const ready = Boolean(authenticated && memoryAccount && !longMemoryBusy);
  const chatKey = String(longMemoryChatSelect.value || "");
  const hasChat = Boolean(chatKey);
  const isGroupChat = chatKey.startsWith("group:");
  if (!isGroupChat) {
    longMemoryCategorySelect.value = "fact";
  }
  refreshLongMemoryBtn.disabled = !ready;
  longMemoryChatSelect.disabled = !ready || !longMemoryChatOptions.length;
  longMemoryCategorySelect.disabled = !ready || !hasChat || !isGroupChat;
  longMemoryInput.disabled = !ready || !hasChat;
  addLongMemoryBtn.disabled = !ready || !hasChat;
  for (const btn of longMemoryList.querySelectorAll ? longMemoryList.querySelectorAll("button") : []) {
    btn.disabled = !ready;
  }
}

function clearLongMemoryUI() {
  longMemoryRequest?.abort();
  longMemoryRequest = null;
  longMemoryBusy = false;
  longMemorySummarySig = "";
  longMemoryAccount = null;
  longMemoryChatOptions = [];
  longMemoryFacts = [];
  longMemoryCountMeta.textContent = "0 条";
  longMemoryChatSelect.replaceChildren();
  longMemoryChatSelect.value = "";
  longMemoryCategorySelect.value = "fact";
  longMemoryInput.value = "";
  longMemoryMsg.textContent = "";
  longMemoryList.replaceChildren(element("div", "meta", "暂无长期事实记忆"));
  updateLongMemoryControls();
}

function renderLongMemoryFacts(facts) {
  longMemoryFacts = Array.isArray(facts) ? facts : [];
  longMemoryCountMeta.textContent = `${longMemoryFacts.length} 条`;
  if (!longMemoryFacts.length) {
    longMemoryList.replaceChildren(element("div", "meta", "暂无长期事实记忆"));
    updateLongMemoryControls();
    return;
  }
  const nodes = longMemoryFacts.map(fact => {
    const item = element("div", "long-memory-item");
    const head = element("div", "long-memory-head");
    const left = element("div", "row");
    const scopeLabel = fact.scope === "public" ? "群公开" : "私密";
    const catLabel = Object.hasOwn(LONG_MEMORY_CATEGORY_LABELS, fact.category)
      ? LONG_MEMORY_CATEGORY_LABELS[fact.category]
      : "事实";
    left.append(
      element("code", "", fact.chat_key),
      element("span", "badge", scopeLabel),
      element("span", "badge", catLabel),
      element("span", "badge" + (fact.source === "manual" ? " badge-ok" : ""), fact.source === "manual" ? "手动" : "自动"),
      element("span", "meta", shortTime(fact.updated_at)),
    );
    const delBtn = actionButton("danger small", "删除", () => deleteLongMemoryFact(fact.id));
    head.append(left, delBtn);
    item.append(head, element("p", "memory-content", fact.content));
    return item;
  });
  longMemoryList.replaceChildren(...nodes);
  updateLongMemoryControls();
  scheduleRailScrollSync();
}

function renderLongMemorySummary(data, forceLoad = false) {
  const summary = data.long_memory_summary || { total_facts: 0, chats: [] };
  const keys = [];
  const seen = new Set();
  const pushKey = key => {
    if (typeof key === "string" && key && !seen.has(key)) {
      seen.add(key);
      keys.push(key);
    }
  };
  for (const id of data.allowed_private_qq || []) pushKey(`private:${id}`);
  for (const id of data.allowed_group_ids || []) pushKey(`group:${id}`);
  for (const item of summary.chats || []) pushKey(item.chat_key);

  if (JSON.stringify(keys) !== JSON.stringify(longMemoryChatOptions)) {
    const prev = longMemoryChatSelect.value;
    longMemoryChatOptions = keys;
    longMemoryChatSelect.replaceChildren(
      ...keys.map(key => {
        const opt = element("option", "", key);
        opt.value = key;
        return opt;
      })
    );
    longMemoryChatSelect.value = keys.includes(prev) ? prev : (keys[0] || "");
  }
  const sig = `${memoryAccount || ""}|${JSON.stringify(summary)}`;
  if (longMemoryAccount !== memoryAccount) {
    longMemoryRequest?.abort();
    longMemoryRequest = null;
    longMemoryBusy = false;
    longMemorySummarySig = "";
    longMemoryAccount = memoryAccount;
    renderLongMemoryFacts([]);
  }
  if (!memoryAccount) {
    longMemoryCountMeta.textContent = "0 条";
    longMemoryList.replaceChildren(element("div", "meta", "在线授权后可查看长期事实记忆"));
    updateLongMemoryControls();
    return;
  }
  const totalFacts = Number(summary.total_facts || 0);
  if (totalFacts === 0) {
    longMemorySummarySig = sig;
    renderLongMemoryFacts([]);
    return;
  }
  if (forceLoad || sig !== longMemorySummarySig) {
    loadLongMemoryFacts(sig);
  } else {
    updateLongMemoryControls();
  }
}

async function loadLongMemoryFacts(expectedSig = "") {
  if (!authenticated || !memoryAccount || longMemoryBusy) return;
  const generation = authGeneration;
  const targetAccount = memoryAccount;
  const request = new AbortController();
  longMemoryRequest?.abort();
  longMemoryRequest = request;
  longMemoryBusy = true;
  updateLongMemoryControls();
  try {
    const res = await adminFetch("/api/long-memory", { signal: request.signal });
    if (generation !== authGeneration || memoryAccount !== targetAccount || longMemoryRequest !== request) return;
    const body = await res.json();
    if (generation !== authGeneration || memoryAccount !== targetAccount || longMemoryRequest !== request) return;
    if (!res.ok) throw new Error(body.error || `HTTP ${res.status}`);
    if (body.account_id && body.account_id !== targetAccount) return;
    if (expectedSig) longMemorySummarySig = expectedSig;
    renderLongMemoryFacts(body.facts || []);
  } catch (error) {
    if (generation === authGeneration && memoryAccount === targetAccount && longMemoryRequest === request && error.name !== "AbortError") {
      longMemoryMsg.className = "msg err";
      longMemoryMsg.textContent = `加载长期记忆失败：${error.message || "请重试"}`;
    }
  } finally {
    if (longMemoryRequest === request) {
      longMemoryRequest = null;
      if (generation === authGeneration) {
        longMemoryBusy = false;
        updateLongMemoryControls();
      }
    }
  }
}

async function addLongMemoryFact() {
  if (!authenticated || !memoryAccount || longMemoryBusy) return;
  const chatKey = longMemoryChatSelect.value;
  const content = longMemoryInput.value.trim();
  if (!chatKey) {
    longMemoryMsg.className = "msg err";
    longMemoryMsg.textContent = "请先选择会话。";
    return;
  }
  if (!content) {
    longMemoryMsg.className = "msg err";
    longMemoryMsg.textContent = "请输入要记住的内容。";
    return;
  }
  const generation = authGeneration;
  longMemoryBusy = true;
  updateLongMemoryControls();
  longMemoryMsg.className = "msg";
  longMemoryMsg.textContent = "正在保存长期记忆…";
  try {
    const category = chatKey.startsWith("group:") ? (longMemoryCategorySelect.value || "fact") : "fact";
    const res = await adminFetch("/api/long-memory/add", {
      method: "POST",
      body: JSON.stringify({ chat_key: chatKey, content, category }),
    });
    if (generation !== authGeneration) return;
    const body = await res.json();
    if (generation !== authGeneration) return;
    if (!res.ok) throw new Error(body.error || `HTTP ${res.status}`);
    longMemoryInput.value = "";
    longMemoryMsg.className = "msg ok";
    longMemoryMsg.textContent = "已保存到长期事实记忆。";
    longMemoryBusy = false;
    await loadLongMemoryFacts();
  } catch (error) {
    if (generation === authGeneration && error.name !== "AbortError") {
      longMemoryMsg.className = "msg err";
      longMemoryMsg.textContent = `保存失败：${error.message || "请重试"}`;
    }
  } finally {
    if (generation === authGeneration) {
      longMemoryBusy = false;
      updateLongMemoryControls();
    }
  }
}

async function deleteLongMemoryFact(id) {
  if (!authenticated || !memoryAccount || longMemoryBusy) return;
  if (!window.confirm("确认删除这条长期事实记忆？")) return;
  const generation = authGeneration;
  longMemoryBusy = true;
  updateLongMemoryControls();
  longMemoryMsg.className = "msg";
  longMemoryMsg.textContent = "正在删除…";
  try {
    const res = await adminFetch("/api/long-memory/delete", {
      method: "POST",
      body: JSON.stringify({ id }),
    });
    if (generation !== authGeneration) return;
    const body = await res.json();
    if (generation !== authGeneration) return;
    if (!res.ok) throw new Error(body.error || `HTTP ${res.status}`);
    longMemoryMsg.className = "msg ok";
    longMemoryMsg.textContent = "已删除该条长期记忆。";
    longMemoryBusy = false;
    await loadLongMemoryFacts();
  } catch (error) {
    if (generation === authGeneration && error.name !== "AbortError") {
      longMemoryMsg.className = "msg err";
      longMemoryMsg.textContent = `删除失败：${error.message || "请重试"}`;
    }
  } finally {
    if (generation === authGeneration) {
      longMemoryBusy = false;
      updateLongMemoryControls();
    }
  }
}

refreshLongMemoryBtn.addEventListener("click", () => {
  longMemoryMsg.textContent = "";
  loadLongMemoryFacts();
});
longMemoryChatSelect.addEventListener("change", () => updateLongMemoryControls());
addLongMemoryBtn.addEventListener("click", () => addLongMemoryFact());
