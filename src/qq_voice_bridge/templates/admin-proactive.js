const proactiveDashboard = (() => {
  const node = id => document.getElementById(id);
  const policyFields = [
    ["enabled", "checkbox"],
    ["quiet_hours_enabled", "checkbox"],
    ["quiet_start", "time"],
    ["quiet_end", "time"],
    ["timezone", "text"],
    ["hourly_limit", "number"],
    ["daily_limit", "number"],
    ["min_interval_sec", "number"],
    ["max_unreplied_streak", "number"],
    ["unreplied_cooldown_sec", "number"],
    ["proactive_daily_token_limit", "number"],
    ["proactive_daily_call_limit", "number"],
    ["allow_users", "list"],
    ["deny_users", "list"],
    ["allow_groups", "list"],
    ["deny_groups", "list"],
  ];
  const taskLabels = { reminder: "提醒", morning_greeting: "早安", night_greeting: "晚安",
    important_date: "重要日期", study_plan: "学习计划", follow_up: "跟进", custom_schedule: "自定义" };
  const statuses = { active: "启用", paused: "暂停", cancelled: "已取消", completed: "已完成",
    sent: "已发送", failed: "失败", unknown: "结果未知", skipped: "已跳过" };
  const periodLabels = { once: "一次", date: "指定日期", daily: "每日", weekly: "每周", interval: "固定间隔" };
  const reasons = { allowed: "符合策略", paused: "全局已暂停", disabled: "场景已关闭",
    session_not_allowed: "会话不在允许范围", denied: "命中黑名单", opt_out: "已退订",
    not_allowlisted: "未命中白名单", not_subscribed: "未订阅", quiet_hours: "免打扰时段",
    hourly_limit: "达到每小时上限", daily_limit: "达到每日上限", min_interval: "未达到最短间隔",
    unreplied_cooldown: "连续未回复冷却", duplicate: "重复消息", session_offline: "会话离线",
    group_muted: "群聊静音", llm_budget: "额度受限，降级为普通文本" };
  const policy = { ready: false };
  const scheduler = { ready: false };
  const selfCheck = {};
  let paused = false;
  let taskAccount;
  let offset = 0;
  let editing = null;
  let policyDirty = false;

  function setMessage(id, text, style = "") {
    node(id).className = style ? `msg ${style}` : "msg";
    node(id).textContent = text;
  }

  function controls() {
    node("proactivePolicyFields").disabled = !authenticated || !policy.ready || Boolean(policy.request);
    node("proactivePauseBtn").disabled = node("proactivePolicyFields").disabled;
    node("schedulerTaskFields").disabled = !authenticated || !scheduler.ready || Boolean(scheduler.request);
    node("schedulerPrevBtn").disabled = Boolean(scheduler.request);
    node("schedulerNextBtn").disabled = Boolean(scheduler.request);
    node("configSelfCheckBtn").disabled = !authenticated || Boolean(selfCheck.request);
  }

  async function run(channel, messageId, operation) {
    if (!authenticated || channel.request) return;
    const generation = authGeneration;
    const controller = new AbortController();
    channel.request = controller;
    const current = () => generation === authGeneration && !controller.signal.aborted;
    const request = async (url, body) => {
      const options = { signal: controller.signal };
      if (body !== undefined) Object.assign(options, { method: "POST", body: JSON.stringify(body) });
      const response = await adminFetch(url, options);
      const data = await response.json();
      if (!current()) throw new DOMException("Request canceled", "AbortError");
      if (!response.ok) throw new Error(data.error || `请求失败（${response.status}）`);
      return data;
    };
    controls();
    try {
      await operation(request, current);
    } catch (error) {
      if (current() && error.name !== "AbortError") {
        setMessage(messageId, error.message || "操作失败，请重试。", "err");
      }
    } finally {
      if (channel.request === controller) {
        channel.request = null;
        controls();
      }
    }
  }

  function renderPolicy(values, syncFields) {
    paused = Boolean(values.paused);
    const badge = node("proactiveStateBadge");
    badge.textContent = paused ? "全部已暂停" : values.enabled ? "主动场景已启用" : "主动场景关闭";
    badge.className = values.enabled && !paused ? "badge badge-ok" : "badge";
    node("proactivePauseBtn").textContent = paused ? "恢复主动消息" : "一键暂停全部主动消息";
    if (!syncFields) return;
    for (const [key, type] of policyFields) {
      const input = node("proactive-" + key);
      if (type === "checkbox") input.checked = Boolean(values[key]);
      else input.value = type === "list" ? (values[key] || []).join(", ") : String(values[key] ?? "");
    }
    policyDirty = false;
  }

  function labeledRow(labels, values) {
    const row = tableRow(values);
    [...row.children].forEach((cell, index) => cell.setAttribute("data-label", labels[index]));
    return row;
  }

  function renderProactive(data) {
    renderPolicy(data.policy, !policyDirty);
    const stats = data.stats || {};
    const { allowed = 0, llm_budget = 0, sent = 0, failed = 0, unknown = 0, degraded = 0, ...blocked } = stats;
    const count = Object.values(blocked).reduce((total, value) => total + value, 0);
    const cards = [["允许", allowed + llm_budget], ["拦截", count], ["已发送", sent],
      ["失败", failed], ["未知", unknown], ["降级", llm_budget + degraded]];
    node("proactiveStats").replaceChildren(...cards.map(([label, value]) => {
      const card = element("div");
      card.append(element("dt", "", label), element("dd", "", String(value)));
      return card;
    }));
    const rows = (data.decisions || []).slice().reverse().map(item => labeledRow(
      ["时间", "场景", "结果", "原因"], [localTime(Date.parse(item.timestamp) / 1000),
        taskLabels[item.kind] || ({ chime_in: "插话", digest: "日报", keyword: "关键词", poke: "拍一拍" })[item.kind] || "其他",
        item.allowed ? "允许" : "拦截", reasons[item.reason] || "其他"]));
    node("proactiveDecisionsBody").replaceChildren(...(rows.length ? rows : [emptyRow(4, "暂无决策")]));
    const groups = (data.groups || []).map(group => element("li", "",
      `${group.group_id} · 插话${group.chime_enabled ? "开启" : "关闭"} · ${group.chime_prob * 100}% · 冷却 ${group.chime_cooldown_sec} 秒${group.muted ? " · 已静音" : ""}`));
    node("proactiveGroups").replaceChildren(...(groups.length ? groups : [element("li", "meta", "暂无白名单群")]));
    policy.ready = true;
  }

  function localTime(epoch) {
    if (!Number.isFinite(epoch)) return "—";
    const date = new Date(epoch * 1000);
    return Number.isFinite(date.getTime()) ? date.toLocaleString("zh-CN", { hour12: false }) : "—";
  }

  function taskButton(label, handler) {
    const button = element("button", "secondary small", label);
    button.type = "button";
    button.addEventListener("click", handler);
    return button;
  }

  function renderTasks(data, pageOffset) {
    scheduler.ready = data.available;
    offset = pageOffset;
    node("schedulerPrevBtn").hidden = offset === 0;
    const next = node("schedulerNextBtn");
    next.hidden = data.next_offset == null;
    next.nextOffset = data.next_offset;
    const rows = data.tasks.map(task => {
      const actions = element("div", "row proactive-actions");
      if (task.status === "active" || task.status === "paused") {
        const active = task.status === "active";
        actions.append(
          taskButton(active ? "暂停" : "恢复", () => mutateTask("/toggle", {
            task_id: task.task_id, action: active ? "pause" : "resume",
          })),
          taskButton("编辑", () => editTask(task)),
          taskButton("删除", () => {
            if (authenticated && !scheduler.request && window.confirm("取消这条定时任务？")) {
              return mutateTask("/delete", { task_id: task.task_id });
            }
          }),
        );
      }
      return labeledRow(["任务", "下次执行", "状态", "上次结果", "内容", "操作"], [
        `${task.chat_type === "group" ? "群聊" : "私聊"} · ${taskLabels[task.kind]} · ${periodLabels[task.schedule_type]}`,
        localTime(task.next_run_at), statuses[task.status] || "—",
        [statuses[task.last_status], task.last_error].filter(Boolean).join(" · ") || "—",
        task.content_masked || "—", actions,
      ]);
    });
    node("schedulerTasksBody").replaceChildren(...(rows.length ? rows :
      [emptyRow(6, data.message || "暂无定时任务")]));
  }

  async function loadTasks(request, current, pageOffset) {
    const url = "/api/scheduler/tasks" + (pageOffset ? `?offset=${pageOffset}` : "");
    const data = await request(url);
    if (current()) renderTasks(data, pageOffset);
  }

  function refreshTasks(pageOffset = offset) {
    return run(scheduler, "schedulerMsg", async (request, current) => {
      setMessage("schedulerMsg", "");
      await loadTasks(request, current, pageOffset);
    });
  }

  function refresh(account, syncForms) {
    if (syncForms) {
      run(policy, "proactiveMsg", async (request, current) => {
        setMessage("proactiveMsg", "");
        const data = await request("/api/proactive/status");
        if (current()) renderProactive(data);
      });
      if (selfCheck.shown) runSelfCheck();
    }
    if (taskAccount !== account) {
      clearScheduler();
      taskAccount = account;
      refreshTasks(0);
    } else if (syncForms) {
      refreshTasks();
    }
    controls();
  }

  function savePolicy(path, body, message, syncFields) {
    return run(policy, "proactiveMsg", async (request, current) => {
      setMessage("proactiveMsg", "正在保存…");
      const result = await request(path, body);
      if (!current()) return;
      renderPolicy(result.policy, syncFields);
      setMessage("proactiveMsg", message, "ok");
    });
  }

  const ruleFields = {
    schedulerOnce: ["once"], schedulerDate: ["date"], schedulerTime: ["daily", "weekly", "date"],
    schedulerWeekday: ["weekly"], schedulerInterval: ["interval"], schedulerTimezone: ["daily", "weekly", "date"],
  };
  function schedulerVisibility() {
    const period = node("schedulerPeriod").value;
    for (const [id, periods] of Object.entries(ruleFields)) {
      const visible = periods.includes(period);
      node(id + "Field").hidden = !visible;
      node(id).required = visible;
    }
    const catchup = node("schedulerMissed").value === "catch_up_once";
    node("schedulerCatchupField").hidden = !catchup;
    node("schedulerCatchup").required = catchup;
    const group = node("schedulerChatType").value === "group";
    if (group && !editing) node("schedulerKind").value = "reminder";
    node("schedulerKind").disabled = Boolean(editing) || group;
    const reminder = node("schedulerKind").value === "reminder";
    node("schedulerUseLlm").disabled = reminder;
    if (reminder) node("schedulerUseLlm").checked = false;
  }

  function scheduleSpec(period) {
    if (period === "once") return { run_at: new Date(node("schedulerOnce").value).getTime() / 1000 };
    if (period === "interval") return { seconds: Number(node("schedulerInterval").value) };
    const [hour, minute] = node("schedulerTime").value.split(":").map(Number);
    if (period === "date") return { date: node("schedulerDate").value, hour, minute };
    if (period === "weekly") return { weekday: Number(node("schedulerWeekday").value), hour, minute };
    return { hour, minute };
  }

  function resetEditor() {
    editing = null;
    node("schedulerTaskForm").reset?.();
    for (const id of ["schedulerTarget", "schedulerContent"]) {
      node(id).disabled = false;
      node(id).value = "";
      node(id).required = true;
    }
    node("schedulerContent").placeholder = "";
    node("schedulerChatType").disabled = false;
    node("schedulerSaveBtn").textContent = "新增任务";
    node("schedulerCancelEditBtn").hidden = true;
    schedulerVisibility();
  }

  function editTask(task) {
    if (!authenticated || scheduler.request || !scheduler.ready) return;
    const spec = task.schedule_spec;
    const two = value => String(value).padStart(2, "0");
    const date = new Date(spec.run_at * 1000);
    const once = Number.isFinite(date.getTime())
      ? `${date.getFullYear()}-${two(date.getMonth() + 1)}-${two(date.getDate())}T${two(date.getHours())}:${two(date.getMinutes())}`
      : "";
    const inputs = {
      schedulerChatType: task.chat_type, schedulerTarget: task.target_id, schedulerKind: task.kind,
      schedulerPeriod: task.schedule_type, schedulerDate: spec.date || "", schedulerOnce: once,
      schedulerTime: spec.hour == null ? "" : `${two(spec.hour)}:${two(spec.minute)}`,
      schedulerWeekday: spec.weekday ?? 0, schedulerInterval: spec.seconds ?? "",
      schedulerTimezone: task.timezone, schedulerMissed: task.missed_policy,
      schedulerCatchup: task.max_catchup_sec, schedulerContent: "",
    };
    for (const [id, value] of Object.entries(inputs)) node(id).value = String(value);
    editing = { task, originalSpec: JSON.stringify(scheduleSpec(task.schedule_type)) };
    node("schedulerChatType").disabled = true;
    node("schedulerTarget").disabled = true;
    node("schedulerContent").required = false;
    node("schedulerContent").placeholder = "留空保留原内容";
    node("schedulerUseLlm").checked = task.use_llm;
    node("schedulerSaveBtn").textContent = "保存任务";
    node("schedulerCancelEditBtn").hidden = false;
    schedulerVisibility();
    node("schedulerTaskForm").scrollIntoView?.({ block: "nearest" });
  }

  function mutateTask(suffix, body) {
    return run(scheduler, "schedulerMsg", async (request, current) => {
      setMessage("schedulerMsg", "正在保存…");
      await request("/api/scheduler/tasks" + suffix, body);
      if (!current()) return;
      if (suffix === "" || editing?.task.task_id === body.task_id) resetEditor();
      setMessage("schedulerMsg", suffix === "/delete" ? "任务已取消。" : "任务已保存。", "ok");
      await loadTasks(request, current, suffix === "" ? 0 : offset);
    });
  }

  function submitTask(event) {
    event.preventDefault();
    if (!authenticated || !scheduler.ready || scheduler.request) return;
    const period = node("schedulerPeriod").value;
    const spec = scheduleSpec(period);
    const content = node("schedulerContent").value.trim();
    const patch = {
      missed_policy: node("schedulerMissed").value,
      use_llm: Boolean(node("schedulerUseLlm").checked),
    };
    if (patch.missed_policy === "catch_up_once") patch.max_catchup_sec = Number(node("schedulerCatchup").value);
    if (!editing || period !== editing.task.schedule_type || JSON.stringify(spec) !== editing.originalSpec) {
      Object.assign(patch, { schedule_type: period, schedule_spec: spec });
    }
    const timezone = node("schedulerTimezone").value.trim();
    if (ruleFields.schedulerTimezone.includes(period) && timezone !== editing?.task.timezone) patch.timezone = timezone;
    if (content || !editing) patch.content = content;
    if (editing) return mutateTask("/update", { task_id: editing.task.task_id, ...patch });
    return mutateTask("", { chat_type: node("schedulerChatType").value,
      target_id: node("schedulerTarget").value.trim(), kind: node("schedulerKind").value, ...patch });
  }

  function runSelfCheck() {
    return run(selfCheck, "configSelfCheckResults", async (request, current) => {
      const results = node("configSelfCheckResults");
      results.textContent = "正在检查本地配置…";
      const data = await request("/api/config/self-check");
      if (!current()) return;
      const names = { ok: "正常", warning: "警告", error: "错误" };
      const styles = { ok: "badge-ok", warning: "badge-warn", error: "badge-err" };
      const badge = status => element("span", "badge " + styles[status], names[status]);
      const summary = element("div", "row proactive-actions");
      summary.append(badge(data.overall), element("span", "meta",
        `正常 ${data.counts.ok} · 警告 ${data.counts.warning} · 错误 ${data.counts.error}`));
      const list = element("ul", "config-check-items");
      for (const item of data.items) {
        const row = element("li");
        row.append(badge(item.status), element("strong", "", item.title),
          element("span", "meta", [item.summary, ...(item.details || [])].join(" · ")));
        list.append(row);
      }
      selfCheck.shown = true;
      results.replaceChildren(summary, list);
    });
  }

  function abort(channel) {
    channel.request?.abort();
    channel.request = null;
  }

  function clearScheduler() {
    abort(scheduler);
    scheduler.ready = false;
    taskAccount = undefined;
    offset = 0;
    resetEditor();
    node("schedulerPrevBtn").hidden = true;
    node("schedulerNextBtn").hidden = true;
    node("schedulerTasksBody").replaceChildren();
    setMessage("schedulerMsg", "");
  }

  function clear() {
    abort(policy);
    abort(selfCheck);
    policy.ready = false;
    selfCheck.shown = false;
    clearScheduler();
    renderPolicy({}, true);
    node("proactiveStateBadge").textContent = "";
    for (const id of ["proactiveStats", "proactiveGroups", "proactiveDecisionsBody", "configSelfCheckResults"]) {
      node(id).replaceChildren();
    }
    setMessage("proactiveMsg", "");
    controls();
  }

  node("proactivePolicyForm").addEventListener("input", () => { policyDirty = true; });
  node("proactivePolicyForm").addEventListener("submit", event => {
    event.preventDefault();
    if (!policy.ready) return;
    const body = Object.fromEntries(policyFields.map(([key, type]) => {
      const input = node("proactive-" + key);
      const value = input.value.trim();
      if (type === "checkbox") return [key, Boolean(input.checked)];
      if (type === "number") return [key, Number(value)];
      if (type === "list") return [key, value.split(/[\s,，]+/).filter(Boolean)];
      return [key, value];
    }));
    return savePolicy("/api/proactive/policy", body, "策略已保存。", true);
  });
  node("proactivePolicyResetBtn").addEventListener("click", () =>
    savePolicy("/api/proactive/policy", { reset: true }, "已恢复默认策略。", true));
  node("proactivePauseBtn").addEventListener("click", () =>
    savePolicy("/api/proactive/pause", { paused: !paused }, paused ? "已恢复主动消息。" : "已暂停全部主动消息。", false));
  for (const id of ["schedulerChatType", "schedulerKind", "schedulerPeriod", "schedulerMissed"]) {
    node(id).addEventListener("change", schedulerVisibility);
  }
  node("schedulerTaskForm").addEventListener("submit", submitTask);
  node("schedulerCancelEditBtn").addEventListener("click", resetEditor);
  node("schedulerPrevBtn").addEventListener("click", () => refreshTasks(Math.max(0, offset - 50)));
  node("schedulerNextBtn").addEventListener("click", () => refreshTasks(node("schedulerNextBtn").nextOffset));
  node("configSelfCheckBtn").addEventListener("click", runSelfCheck);
  return { refresh, clear };
})();
