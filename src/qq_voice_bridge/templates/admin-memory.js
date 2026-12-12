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
