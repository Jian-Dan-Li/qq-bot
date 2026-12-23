const { clearLLMDashboard, syncLLMDashboard } = (() => {
  const node = id => document.getElementById(id);
  const range = node("llmRange");
  const refresh = node("llmRefresh");
  const reset = node("llmResetCircuits");
  const fields = node("llmPolicyFields");
  const globalTokens = node("llmGlobalTokens");
  const globalCalls = node("llmGlobalCalls");
  const retentionPreset = node("llmRetentionPreset");
  const retentionCustom = node("llmRetentionCustom");
  const retentionDays = node("llmRetentionDays");
  const metricsMsg = node("llmMetricsMsg");
  const policyMsg = node("llmPolicyMsg");
  const toggles = {
    smart_routing_enabled: node("llmSmartRouting"),
    context_summary_enabled: node("llmContextSummary"),
    cache_enabled: node("llmCacheEnabled"),
  };
  const dimensions = { models: "模型", groups: "群聊", users: "用户" };
  const eventLabels = {
    budget_denied: "额度不足", circuit_open: "熔断", paid_blocked: "未授权付费模型拦截",
    unknown_outcome: "上游结果不明",
  };
  const reasonLabels = {
    rate_limited: "限流", quota_exhausted: "上游额度耗尽", model_unavailable: "模型不可用",
    network: "网络错误", unknown_outcome: "结果不明", authorization_required: "需要授权",
    global: "全局", ...dimensions,
  };
  const costLabels = { paid: "付费", unknown: "费用未知", free: "免费", subscription: "订阅" };

  let account;
  let metricsRequest = null;
  let resetPending = false;
  let policyPending = false;
  let revision = null;
  let policy = {};
  let candidates = [];
  let authorizationInputs = [];
  let limitRows = [];
  let detailedMetrics = false;

  const count = value => Number.isFinite(value) ? value : 0;
  const format = value => count(value).toLocaleString("zh-CN");
  const percent = value => (count(value) * 100).toFixed(1) + "%";
  const actual = row => count(row.actual_input_tokens) + count(row.actual_output_tokens);
  const estimated = row => count(row.estimated_input_tokens) + count(row.estimated_output_tokens);
  const latency = value => format(Math.round(count(value))) + " ms";

  function renderTotals(data) {
    const stats = data ? [
      ["逻辑调用 / 上游尝试", format(data.logical_requests) + " / " + format(data.upstream_attempts)],
      ["实际 / 估算 Token", format(actual(data)) + " / " + format(estimated(data))],
      ["综合缓存命中率", percent(data.cache_hit_rate),
        "应用命中 " + format(data.application_cache_hits) + " · 上游命中 " + format(data.upstream_cache_hits)
        + " · 合并请求 " + format(data.coalesced),
        "实际缓存 Token " + format(data.actual_cached_input_tokens)
        + " · 估算缓存 Token " + format(data.estimated_cached_input_tokens)
        + " · 上游未回报 " + format(data.cache_unavailable_attempts) + " 次",
        "上游命中率 " + (data.upstream_cache_hit_rate == null ? "未回报" : percent(data.upstream_cache_hit_rate))
        + " · 实际回报 " + format(data.cache_reported_attempts) + " 次"],
      ["平均延迟 / 失败率", latency(data.average_latency_ms) + " / " + percent(data.failure_rate)],
    ] : [];
    node("llmMetrics").replaceChildren(...stats.map(([label, value, ...details]) => {
      const entry = element("div", "llm-metric");
      entry.append(element("dt", "meta", label), element("dd", "", value));
      for (const detail of details) entry.append(element("dd", "meta", detail));
      return entry;
    }));
  }

  function renderTrend(buckets = []) {
    const maxTokens = Math.max(0, ...buckets.map(row => actual(row) + estimated(row)));
    const maxCalls = Math.max(0, ...buckets.map(row => count(row.logical_requests)));
    const hasData = maxTokens > 0 || maxCalls > 0 || buckets.some(row => count(row.upstream_attempts));
    node("llmTrendScale").textContent = hasData
      ? "北京时间 · 调用 0–" + format(maxCalls) + " · Token 0–" + format(maxTokens) : "";
    function bar(label, value, max, cls) {
      const item = element("div", "llm-bar");
      const meter = element("progress", cls);
      meter.max = max || 1;
      meter.value = value;
      meter.setAttribute("aria-label", label + " " + format(value));
      item.append(meter, element("span", "meta", format(value)));
      return item;
    }
    const rows = hasData ? buckets.map(bucket => {
      const row = element("div", "llm-trend-row");
      const time = element("time", "meta", String(bucket.bucket || "").replace("T", " ").replace(/\+08:00$/, ""));
      time.dateTime = bucket.bucket;
      row.append(time, bar("逻辑调用", count(bucket.logical_requests), maxCalls, "llm-bar-calls"),
        bar("Token", actual(bucket) + estimated(bucket), maxTokens, "llm-bar-tokens"));
      return row;
    }) : [element("p", "meta", "暂无统计数据")];
    node("llmTrend").replaceChildren(...rows);
  }

  function renderAlerts(circuits = [], alerts = [], counts) {
    const rows = circuits.filter(item => item.retry_after_sec > 0 || item.probing).map(item => {
      const reason = reasonLabels[item.reason] || "等待恢复";
      const detail = item.probing ? "正在探测" : "约 " + Math.ceil(item.retry_after_sec) + " 秒后可探测";
      return element("li", "llm-warning", [item.provider, item.model, reason, detail].filter(Boolean).join(" · "));
    });
    for (const event of alerts) {
      const timestamp = event.last_ts ?? event.ts;
      const time = Number.isFinite(timestamp)
        ? new Intl.DateTimeFormat("zh-CN", {
          timeZone: "Asia/Shanghai", month: "numeric", day: "numeric", hour: "2-digit", minute: "2-digit",
        }).format(new Date(timestamp * 1000)) : "";
      rows.push(element("li", "", [
        time, eventLabels[event.kind] || "运行异常", reasonLabels[event.reason],
        event.count > 1 ? "×" + format(event.count) : "",
      ].filter(Boolean).join(" · ")));
    }
    for (const [key, total] of Object.entries(counts || {})) {
      if (total && eventLabels[key]) rows.push(element("li", "", eventLabels[key] + " · " + format(total) + " 条"));
    }
    node("llmAlerts").replaceChildren(...(rows.length ? rows : [element("li", "meta", "暂无打开的熔断或近期告警")]));
  }

  function renderMetrics(data) {
    renderTotals(data);
    renderTrend(data?.trend);
    const rows = Object.entries(data?.models || {}).map(([model, row]) => tableRow([
      model, format(row.upstream_attempts), format(actual(row)), format(estimated(row)),
      latency(row.average_latency_ms), percent(row.failure_rate),
    ], ["模型", "调用", "实际 Token", "估算 Token", "平均延迟", "失败率"]));
    node("llmModels").replaceChildren(...(rows.length ? rows : [emptyRow(6, "暂无模型数据")]));
    renderAlerts(data?.circuits, data?.alerts, data?.alert_counts);
    node("llmScopeLabel").textContent = data?.scope === "account"
      ? "当前活跃账号" : data?.scope === "global" ? "全局统计" : "";
  }

  async function loadMetrics() {
    if (!authenticated) return;
    metricsRequest?.abort();
    const controller = new AbortController();
    const generation = authGeneration;
    const chosenRange = range.value === "7d" ? "7d" : "24h";
    metricsRequest = controller;
    const current = () => generation === authGeneration && !controller.signal.aborted;
    metricsMsg.textContent = "正在加载统计…";
    try {
      const response = await adminFetch("/api/llm/metrics?range=" + chosenRange, { signal: controller.signal });
      if (!current()) return;
      if (!response.ok) throw new Error("metrics unavailable");
      const data = await response.json();
      if (!current()) return;
      renderMetrics(data);
      detailedMetrics = true;
      metricsMsg.textContent = "";
    } catch (error) {
      if (!current() || error.name === "AbortError") return;
      metricsMsg.textContent = "暂时无法获取统计，请刷新重试。";
    } finally {
      if (metricsRequest === controller) metricsRequest = null;
    }
  }

  function capInput(value) {
    const input = element("input");
    input.type = "number";
    input.min = "0";
    input.step = "1";
    input.inputMode = "numeric";
    input.placeholder = "不限";
    input.value = value == null ? "" : String(value);
    return input;
  }

  function control(label, input) {
    const wrapper = element("label", "llm-limit-control", label);
    wrapper.append(input);
    return wrapper;
  }

  function renderLimitRows() {
    node("llmLimitRows").replaceChildren(...limitRows.map(row => row.node));
  }

  function addLimit(kind, id = "", cap = {}, focus = false) {
    const row = element("div", "llm-limit-row");
    let scope;
    if (kind === "models") {
      scope = element("select");
      scope.append(element("option", "", "请选择模型"));
      scope.children[0].value = "";
      const ids = new Set(candidates.map(model => model.id));
      if (id) ids.add(id);
      for (const model of ids) {
        const option = element("option", "", model);
        option.value = model;
        scope.append(option);
      }
    } else {
      scope = element("input");
      scope.type = "text";
      scope.inputMode = "numeric";
      scope.maxLength = 32;
      scope.placeholder = "QQ 号码";
    }
    scope.value = id;
    const tokens = capInput(cap.tokens);
    const calls = capInput(cap.calls);
    const entry = { kind, scope, tokens, calls, node: row };
    row.append(control(dimensions[kind], scope), control("Token", tokens), control("调用", calls),
      actionButton("secondary", "移除", () => {
        limitRows = limitRows.filter(item => item !== entry);
        renderLimitRows();
      }));
    limitRows.push(entry);
    if (focus) {
      renderLimitRows();
      scope.focus?.();
    }
  }

  function updateRetentionInput() {
    const custom = retentionPreset.value === "custom";
    retentionCustom.hidden = !custom;
    retentionDays.disabled = !custom;
    retentionDays.required = custom;
  }

  function renderPolicy(data) {
    revision = data.revision;
    policy = data.policy || {};
    candidates = data.candidates || [];
    for (const [key, input] of Object.entries(toggles)) input.checked = policy[key] === true;
    const global = policy.limits?.global;
    globalTokens.value = global?.tokens == null ? "" : String(global.tokens);
    globalCalls.value = global?.calls == null ? "" : String(global.calls);
    const days = policy.retention_days ?? 90;
    retentionPreset.value = days === 30 || days === 90 ? String(days) : "custom";
    retentionDays.value = retentionPreset.value === "custom" ? String(days) : "";
    updateRetentionInput();
    const options = candidates.filter(model => model.cost_class === "paid" || model.cost_class === "unknown");
    authorizationInputs = options.map(model => {
      const input = element("input");
      input.type = "checkbox";
      input.checked = Boolean(model.explicitly_authorized
        || policy.authorized_paid_models?.includes(model.id) || policy.authorized_paid_models?.includes(model.model));
      input.disabled = Boolean(model.authorization_locked);
      return { model, input };
    });
    const labels = authorizationInputs.map(({ model, input }) => {
      const label = element("label");
      label.append(input, " ", element("span", "",
        model.id + " · " + costLabels[model.cost_class]
        + (model.is_configured_default ? " · 原默认用途可用" : "")
        + (model.authorization_locked ? " · 环境配置授权" : "")));
      return label;
    });
    node("llmPaidModels").replaceChildren(...(labels.length ? labels : [element("p", "meta", "暂无需要授权的模型")]));
    limitRows = [];
    for (const kind of Object.keys(dimensions)) {
      for (const [id, cap] of Object.entries(policy.limits?.[kind] || {})) addLimit(kind, id, cap);
    }
    renderLimitRows();
  }

  function readCap(input) {
    if (input.validity?.badInput) throw new Error("额度必须为非负整数。");
    const value = input.value.trim();
    if (!value) return null;
    if (!/^\d+$/.test(value) || !Number.isSafeInteger(Number(value))) {
      throw new Error("额度必须为非负安全整数。");
    }
    return Number(value);
  }

  function collectPolicy() {
    const rawDays = retentionPreset.value === "custom" ? retentionDays.value.trim() : retentionPreset.value;
    const days = Number(rawDays);
    if (!/^\d+$/.test(rawDays) || days < 1 || days > 3650) {
      throw new Error("保留周期须为 1 到 3650 天的整数。");
    }
    const limits = {
      global: { tokens: readCap(globalTokens), calls: readCap(globalCalls) },
      models: Object.create(null), groups: Object.create(null), users: Object.create(null),
    };
    for (const { kind, scope, tokens, calls } of limitRows) {
      const id = scope.value.trim();
      if (!id || (kind !== "models" && !/^\d{1,32}$/.test(id))) throw new Error("请填写有效的限额对象。");
      if (Object.hasOwn(limits[kind], id)) throw new Error("同一对象只能配置一条限额。");
      limits[kind][id] = { tokens: readCap(tokens), calls: readCap(calls) };
    }
    const editable = new Set(authorizationInputs.filter(({ input }) => !input.disabled)
      .flatMap(({ model }) => [model.id, model.model]));
    const authorized = new Set((policy.authorized_paid_models || []).filter(id => !editable.has(id)));
    for (const { model, input } of authorizationInputs) {
      if (input.checked && !input.disabled) authorized.add(model.id);
    }
    return {
      ...policy, ...Object.fromEntries(Object.entries(toggles).map(([key, input]) => [key, input.checked])),
      limits, authorized_paid_models: [...authorized].sort(), retention_days: days,
    };
  }

  async function requestPolicy(options) {
    const generation = authGeneration;
    const response = await adminFetch("/api/llm/policy", options);
    if (generation !== authGeneration) return null;
    if (response.status === 409) return { conflict: true };
    if (!response.ok) throw new Error("policy unavailable");
    const data = await response.json();
    return generation === authGeneration ? data : null;
  }

  async function loadPolicy() {
    if (!authenticated || policyPending) return;
    const generation = authGeneration;
    policyPending = true;
    fields.disabled = true;
    try {
      const data = await requestPolicy();
      if (data && !data.conflict) renderPolicy(data);
      if (generation === authGeneration) policyMsg.textContent = "";
    } catch {
      if (generation === authGeneration) policyMsg.textContent = "暂时无法读取配置，请刷新重试。";
    } finally {
      if (generation === authGeneration) {
        policyPending = false;
        fields.disabled = revision === null;
      }
    }
  }

  async function savePolicy(event) {
    event.preventDefault();
    if (!authenticated || policyPending || revision === null) return;
    let next;
    try {
      next = collectPolicy();
    } catch (error) {
      policyMsg.textContent = error.message;
      return;
    }
    const generation = authGeneration;
    policyPending = true;
    fields.disabled = true;
    let conflict = false;
    try {
      const data = await requestPolicy({ method: "PATCH", body: JSON.stringify({ revision, policy: next }) });
      if (!data) return;
      if (data.conflict) {
        conflict = true;
        revision = null;
        policyMsg.textContent = "配置已在其他位置更新，正在读取最新版本。";
        const latest = await requestPolicy();
        if (!latest || latest.conflict) return;
        renderPolicy(latest);
        policyMsg.textContent = "配置版本冲突。已载入最新配置，请核对后重新保存。";
      } else {
        renderPolicy(data);
        policyMsg.textContent = "配置已保存。";
      }
    } catch {
      if (generation === authGeneration) policyMsg.textContent = conflict
        ? "配置版本冲突。读取最新配置失败，请刷新重试。" : "保存失败，请检查额度和授权配置后重试。";
    } finally {
      if (generation === authGeneration) {
        policyPending = false;
        fields.disabled = revision === null;
      }
    }
  }

  async function resetCircuits() {
    if (!authenticated || resetPending) return;
    const generation = authGeneration;
    resetPending = reset.disabled = true;
    try {
      const response = await adminFetch("/api/llm/reset-circuits", { method: "POST", body: "{}" });
      if (generation !== authGeneration) return;
      if (!response.ok) throw new Error("reset unavailable");
      await loadMetrics();
    } catch {
      if (generation === authGeneration) metricsMsg.textContent = "复位熔断失败，请重试。";
    } finally {
      if (generation === authGeneration) resetPending = reset.disabled = false;
    }
  }

  function clearLLMDashboard() {
    metricsRequest?.abort();
    metricsRequest = null;
    account = undefined;
    detailedMetrics = policyPending = resetPending = false;
    renderMetrics(null);
    renderPolicy({ policy: {}, revision: null });
    range.value = "24h";
    range.disabled = refresh.disabled = reset.disabled = fields.disabled = true;
    metricsMsg.textContent = policyMsg.textContent = "";
  }

  function syncLLMDashboard(overview, currentAccount) {
    if (!authenticated) return;
    range.disabled = refresh.disabled = false;
    reset.disabled = resetPending;
    if (account !== currentAccount) {
      account = currentAccount;
      detailedMetrics = false;
      renderMetrics({ ...overview, scope: account ? "account" : "global" });
      void loadMetrics();
    } else if (!detailedMetrics && range.value !== "7d") {
      renderTotals(overview);
      renderAlerts(overview.circuits, [], overview.alert_counts);
    }
    if (revision === null && !policyPending && !policyMsg.textContent) void loadPolicy();
  }

  retentionPreset.addEventListener("change", updateRetentionInput);
  range.addEventListener("change", () => {
    detailedMetrics = false;
    renderMetrics(null);
    return loadMetrics();
  });
  refresh.addEventListener("click", () => Promise.all([
    loadMetrics(), revision === null ? loadPolicy() : null,
  ]));
  reset.addEventListener("click", resetCircuits);
  node("llmPolicyForm").addEventListener("submit", savePolicy);
  for (const [id, kind] of [["llmAddModel", "models"], ["llmAddGroup", "groups"], ["llmAddUser", "users"]]) {
    node(id).addEventListener("click", () => {
      if (authenticated && !fields.disabled) addLimit(kind, "", {}, true);
    });
  }
  return { clearLLMDashboard, syncLLMDashboard };
})();
