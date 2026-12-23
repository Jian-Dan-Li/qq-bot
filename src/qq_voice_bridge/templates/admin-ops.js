const opsDashboard = (() => {
  const $ = id => document.getElementById(id);
  const tabs = ["Overview", "Trends", "Diagnostics", "Backups"];
  const labels = { onebot: "OneBot", llm: "模型", tts: "语音", sqlite: "数据库",
    scheduler: "调度器", queue: "队列", budget: "额度", storage: "存储",
    healthy: "正常", warning: "警告", fault: "故障", degraded: "降级", recovering: "恢复中",
    paused: "已暂停", archived: "已归档", resolved: "已恢复", active: "活跃" };
  const pct = n => n == null ? "—" : (100 * n).toFixed(1) + "%";
  const size = n => n == null ? "—" : (n / 1048576).toFixed(2) + " MiB";
  const bytes = n => {
    if (n == null || !Number.isFinite(Number(n))) return "—";
    const value = Number(n);
    if (value < 1024) return value + " B";
    if (value < 1048576) return (value / 1024).toFixed(1) + " KiB";
    return (value / 1048576).toFixed(2) + " MiB";
  };
  const time = t => new Date(typeof t === "number" ? t * 1000 : t).toLocaleString();
  const values = (map, format = String) => Object.entries(map).map(([k, v]) =>
    (labels[k] || k) + " " + format(v)).join(" · ") || "无";
  const row = (...items) => {
    const box = element("div", "ops-row");
    box.append(...items);
    return box;
  };
  const button = (title, click) => {
    const b = element("button", "secondary", title);
    b.type = "button";
    b.addEventListener("click", click);
    return b;
  };
  let active = 0, page = 1, account, controller, writing = false, last = 0;
  let costPolicy = null, costRevision = null, costLoading = false, costForm = null, costController = null;
  const CURRENCIES = ["USD", "CNY", "EUR", "JPY", "GBP"];
  const BILLING_MODES = ["free", "subscription", "pay_as_you_go", "unknown"];
  const BILLING_LABELS = { free: "免费", subscription: "订阅", pay_as_you_go: "按量", unknown: "未知" };

  function table(parent, title, headings, rows) {
    parent.append(element("h3", "", title));
    if (!rows.length) {
      parent.append(element("p", "meta", "暂无记录"));
      return;
    }
    const wrap = element("div", "ops-table");
    const grid = element("table");
    grid.setAttribute("aria-label", title);
    const head = element("thead"), header = element("tr"), body = element("tbody");
    headings.forEach(h => header.append(element("th", "", h)));
    head.append(header);
    for (const cells of rows) {
      const tr = element("tr");
      cells.forEach((value, i) => {
        const td = element("td");
        td.setAttribute("data-label", headings[i]);
        if (value && typeof value === "object") td.append(value);
        else td.textContent = String(value ?? "—");
        tr.append(td);
      });
      body.append(tr);
    }
    grid.append(head, body);
    wrap.append(grid);
    parent.append(wrap);
  }

  async function run(operation, write = false) {
    if (!authenticated || writing) return;
    controller?.abort();
    const current = controller = new AbortController();
    const generation = authGeneration;
    const valid = () => authenticated && generation === authGeneration && !current.signal.aborted;
    writing = write;
    $("opsMsg").textContent = write ? "正在执行…" : "正在读取…";
    const request = async (url, data) => {
      const options = { signal: current.signal };
      if (data) Object.assign(options, { method: "POST", body: JSON.stringify(data) });
      const res = await adminFetch(url, options);
      const payload = await res.json();
      if (!res.ok) throw new Error(payload.error || "操作失败，请刷新重试。");
      return payload;
    };
    try {
      const render = await operation(request);
      if (valid()) {
        $("opsMsg").textContent = "";
        render();
      }
    } catch (error) {
      if (valid()) $("opsMsg").textContent = error.message;
    } finally {
      if (controller === current) {
        controller = null;
        writing = false;
      }
    }
  }

  function action(title, data, url = "/api/ops/backups/action") {
    return button(title, () => {
      if (!authenticated || writing || !window.confirm("确认" + title + "？")) return;
      run(async request => {
        const result = await request(url, data);
        const render = await load(request);
        return () => {
          render();
          $("opsMsg").textContent = result.removed == null ? title + "完成" : "已清理 " + result.removed + " 个文件";
          if (data.target_revision || url.includes("proactive")) loadStatus(true);
        };
      }, true);
    });
  }

  function overview(d) {
    const box = $("opsOverview");
    const { today: m, llm, tts, proactive: p, temp_files: temp } = d;
    const log = d.logging || {};
    const logMode = log.mode === "rotating_file" ? "文件轮转" : "标准输出";
    const logLine = element("p", "", "日志 " + logMode + " · 活动 " + bytes(log.active_bytes ?? 0) +
      " / 总计 " + bytes(log.total_bytes ?? 0) + " · 轮转 " + (log.rotated_count ?? 0) +
      " 个 · 单文件上限 " + bytes(log.max_bytes) + " · 保留 " + (log.backup_count ?? "—") + " 份");
    const grid = element("div", "ops-grid");
    box.replaceChildren(element("p", "", (d.online ? "在线" : "离线") + " · 整体" + labels[d.status] +
      " · 已运行 " + Math.floor(d.uptime_sec / 3600) + " 小时 " + Math.floor(d.uptime_sec / 60 % 60) + " 分钟"), grid);
    for (const [name, component] of Object.entries(d.components)) {
      grid.append(row(labels[name], element("span", "badge ops-" + component.status, labels[component.status])));
    }
    const tokens = ["actual_input", "actual_output", "estimated_input", "estimated_output"]
      .reduce((sum, k) => sum + (llm[k + "_tokens"] || 0), 0);
    const metrics = element("div", "ops-metrics");
    for (const [name, value] of [["今日消息", m.total], ["回复成功", m.total ? pct(m.success_rate) : "—"],
      ["平均耗时", Math.round(m.avg_ms) + " ms"], ["P50", m.p50_ms + " ms"], ["P95", m.p95_ms + " ms"]]) {
      const cell = element("div", "meta", name);
      cell.append(element("strong", "", value));
      metrics.append(cell);
    }
    const check = button("配置自检", () => run(async request => {
      const report = await request("/api/config/self-check");
      return () => { $("opsMsg").textContent = report.overall + " · " +
        report.items.map(i => i.title + " " + i.summary).join(" · "); };
    }));
    box.append(metrics,
      element("p", "meta", "阶段均值（ms） " + values(m.stage_avg_ms, Math.round)),
      element("p", "", "模型近 24 小时 · 调用 " + llm.upstream_attempts + " 次 · " + tokens +
        " Token · 缓存命中 " + pct(llm.cache_hit_rate)),
      element("p", "", "今日全局额度 · " + (llm.today.calls ?? "—") + " / " + (llm.limits.calls ?? "不限") +
        " 次 · " + (llm.today.tokens ?? "—") + " / " + (llm.limits.tokens ?? "不限") + " Token"),
      element("p", "", "语音成功 " + (tts.total ? pct(tts.success_rate) : "—") + " · 排队 " + tts.queued + " · 降级 " + tts.degraded),
      element("p", "", "主动消息" + (p.paused ? "已暂停" : "未暂停") + " · 发送 " + p.sent +
        " · 拦截 " + values(p.blocked) + " · 定时任务 " + d.scheduled_tasks),
      element("p", "", "记忆 " + d.memory_count + " 条 · 数据库 " + size(d.sqlite_bytes) + " · 临时文件 " +
        temp.file_count + " 个 / " + size(temp.total_bytes) + " · 磁盘可用 " + size(d.disk_free_bytes)),
      logLine,
      row(action(p.paused ? "恢复主动消息" : "暂停主动消息", { paused: !p.paused }, "/api/proactive/pause"),
        check, action("清理过期临时文件", { action: "cleanup_temp" })));
    table(box, "后台任务", ["任务", "状态", "重启次数", "操作"], d.tasks.map(t =>
      [t.name, labels[t.status] || t.status, t.restarts, t.controllable ?
        action(t.paused ? "恢复" : "暂停", { name: t.name, action: t.paused ? "resume" : "pause" },
          "/api/ops/tasks/toggle") : "系统托管"]));
  }

  function costNotice(cost) {
    const enabled = cost.enabled === true;
    const parts = ["成本参考估算"];
    if (enabled) {
      const total = cost.total_estimated_cost;
      parts.push("合计 " + (total == null ? "—" : total) + " " + (cost.currency || ""));
      if (cost.has_unknown) parts.push("含未知模型");
    } else {
      parts.push("未启用");
    }
    parts.push(cost.disclaimer || "仅本地参考估算，非真实账单");
    if (!parts.includes("仅本地参考估算，非真实账单")) parts.push("仅本地参考估算，非真实账单");
    return element("p", "meta", parts.join(" · "));
  }

  function costInput(id, type, labelText) {
    const label = element("label", "", labelText);
    const input = element("input");
    input.id = id;
    input.type = type;
    if (type === "number") {
      input.step = "any";
      input.min = "0";
    }
    label.append(input);
    return { label, input };
  }

  function showCostMsg(text, isError) {
    if (!costForm) return;
    costForm.msg.className = "msg" + (isError ? " err" : " ok");
    costForm.msg.textContent = text;
  }

  function renderCostModelList() {
    if (!costForm || !costPolicy) return;
    const box = costForm.modelList;
    box.replaceChildren();
    const models = costPolicy.models && typeof costPolicy.models === "object" ? costPolicy.models : {};
    const entries = Object.entries(models);
    if (!entries.length) {
      box.append(element("p", "meta", "暂无本地模型单价。"));
      return;
    }
    const list = element("div", "ops-cost-models");
    for (const [model, entry] of entries) {
      const item = element("div", "ops-row");
      item.append(element("span", "", model + " · " +
        (BILLING_LABELS[entry.billing_mode] || entry.billing_mode || "未知") +
        " · 输入 " + (entry.input_per_1m ?? "—") + " / 输出 " + (entry.output_per_1m ?? "—") +
        " / 缓存 " + (entry.cached_input_per_1m ?? "—")));
      const edit = element("button", "secondary small", "编辑");
      edit.type = "button";
      edit.addEventListener("click", () => {
        costForm.model.value = model;
        costForm.modeSelect.value = entry.billing_mode || "unknown";
        costForm.input.value = entry.input_per_1m == null ? "" : String(entry.input_per_1m);
        costForm.output.value = entry.output_per_1m == null ? "" : String(entry.output_per_1m);
        costForm.cached.value = entry.cached_input_per_1m == null ? "" : String(entry.cached_input_per_1m);
      });
      item.append(edit);
      list.append(item);
    }
    box.append(list);
  }

  function fillCostForm() {
    if (!costForm || !costPolicy) return;
    costForm.enabledInput.checked = costPolicy.enabled === true;
    const currency = costPolicy.currency || "USD";
    if (!Array.from(costForm.currencySelect.children).some(option => option.value === currency)) {
      const option = element("option", "", currency);
      option.value = currency;
      costForm.currencySelect.append(option);
    }
    costForm.currencySelect.value = currency;
    renderCostModelList();
  }

  async function ensureCostPolicy() {
    if (!authenticated || costLoading) return;
    if (costPolicy) {
      fillCostForm();
      return;
    }
    costLoading = true;
    costController?.abort();
    const controller = costController = new AbortController();
    const generation = authGeneration;
    try {
      const res = await adminFetch("/api/ops/cost-pricing", { signal: controller.signal });
      if (generation !== authGeneration || controller.signal.aborted) return;
      const data = await res.json();
      if (generation !== authGeneration || controller.signal.aborted) return;
      if (!res.ok) throw new Error(data.error || "读取失败");
      const policy = data.policy && typeof data.policy === "object" ? data.policy : {};
      costPolicy = {
        enabled: policy.enabled === true,
        currency: policy.currency || "USD",
        models: { ...(policy.models || {}) },
      };
      costRevision = Number.isInteger(data.revision) ? data.revision : null;
      fillCostForm();
    } catch (error) {
      if (generation === authGeneration && !controller.signal.aborted) {
        showCostMsg("读取成本估算设置失败，请刷新重试。", true);
      }
    } finally {
      if (costController === controller) {
        costController = null;
        costLoading = false;
      }
    }
  }

  function readRate(input) {
    const raw = String(input.value ?? "").trim();
    if (!raw) return null;
    const value = Number(raw);
    return Number.isFinite(value) && value >= 0 ? value : NaN;
  }

  function applyModelRate() {
    if (!costForm || !costPolicy) return;
    const model = String(costForm.model.value || "").trim();
    const mode = costForm.modeSelect.value || "unknown";
    const input = readRate(costForm.input);
    const output = readRate(costForm.output);
    const cached = readRate(costForm.cached);
    if (!model) {
      showCostMsg("请填写模型标识。", true);
      return;
    }
    if ([input, output, cached].some(value => Number.isNaN(value))) {
      showCostMsg("单价必须为非负数字。", true);
      return;
    }
    if (mode === "pay_as_you_go" && [input, output, cached].some(value => value == null)) {
      showCostMsg("按量计费需填写三项单价（可填 0）。", true);
      return;
    }
    if (!costPolicy.models || typeof costPolicy.models !== "object") costPolicy.models = {};
    costPolicy.models[model] = {
      billing_mode: mode, input_per_1m: input, output_per_1m: output, cached_input_per_1m: cached,
    };
    renderCostModelList();
    showCostMsg("已更新本地模型单价（保存后生效）。", false);
  }

  async function saveCostPolicy() {
    if (!authenticated || writing || !costForm) return;
    if (!costPolicy) costPolicy = { enabled: false, currency: "USD", models: {} };
    const payload = {
      enabled: Boolean(costForm.enabledInput.checked),
      currency: String(costForm.currencySelect.value || "USD").trim().toUpperCase(),
      models: { ...(costPolicy.models || {}) },
    };
    const body = { policy: payload };
    if (costRevision != null) body.expected_revision = costRevision;
    const generation = authGeneration;
    costForm.saveBtn.disabled = true;
    try {
      const res = await adminFetch("/api/ops/cost-pricing", {
        method: "POST", body: JSON.stringify(body),
      });
      if (generation !== authGeneration) return;
      const data = await res.json();
      if (generation !== authGeneration) return;
      if (!res.ok) throw new Error(data.error || "保存失败");
      const policy = data.policy && typeof data.policy === "object" ? data.policy : payload;
      costPolicy = {
        enabled: policy.enabled === true,
        currency: policy.currency || "USD",
        models: { ...(policy.models || {}) },
      };
      costRevision = Number.isInteger(data.revision) ? data.revision : costRevision;
      fillCostForm();
      showCostMsg("已保存本地参考成本估算设置。", false);
      if (active === 1) await run(load);
    } catch (error) {
      if (generation === authGeneration) showCostMsg(error.message || "保存失败，请重试。", true);
    } finally {
      if (generation === authGeneration && costForm) costForm.saveBtn.disabled = false;
    }
  }

  function buildCostForm() {
    if (costForm) return costForm.details;
    const details = element("details", "ops-cost-details");
    details.id = "opsCostDetails";
    const summary = element("summary", "", "本地参考成本估算设置");
    details.append(summary);
    const form = element("form", "ops-cost-form");
    form.id = "opsCostForm";
    const enabledLabel = element("label", "ops-cost-check");
    const enabledInput = element("input");
    enabledInput.type = "checkbox";
    enabledInput.id = "opsCostEnabled";
    enabledLabel.append(enabledInput, element("span", "", "启用本地参考成本估算"));
    const currencyLabel = element("label", "", "货币");
    const currencySelect = element("select");
    currencySelect.id = "opsCostCurrency";
    for (const code of CURRENCIES) {
      const option = element("option", "", code);
      option.value = code;
      currencySelect.append(option);
    }
    currencyLabel.append(currencySelect);
    const modelField = costInput("opsCostModel", "text", "模型标识");
    const modeLabel = element("label", "", "计费方式");
    const modeSelect = element("select");
    modeSelect.id = "opsCostBillingMode";
    for (const mode of BILLING_MODES) {
      const option = element("option", "", BILLING_LABELS[mode]);
      option.value = mode;
      modeSelect.append(option);
    }
    modeLabel.append(modeSelect);
    const inputField = costInput("opsCostInputPer1m", "number", "输入 / 百万 Token");
    const outputField = costInput("opsCostOutputPer1m", "number", "输出 / 百万 Token");
    const cachedField = costInput("opsCostCachedInputPer1m", "number", "缓存输入 / 百万 Token");
    const modelList = element("div", "ops-cost-models");
    modelList.id = "opsCostModels";
    const applyBtn = element("button", "secondary", "添加/更新模型单价");
    applyBtn.type = "button";
    applyBtn.id = "opsCostApplyModel";
    const saveBtn = element("button", "", "保存估算设置");
    saveBtn.type = "submit";
    saveBtn.id = "opsCostSave";
    const msg = element("p", "msg", "");
    msg.id = "opsCostMsg";
    msg.setAttribute?.("role", "status");
    form.append(enabledLabel, currencyLabel, modelField.label, modeLabel, inputField.label,
      outputField.label, cachedField.label, row(applyBtn), row(saveBtn), modelList, msg);
    details.append(form);
    costForm = {
      details, form, enabledInput, currencySelect, modeSelect, modelList, msg,
      model: modelField.input, input: inputField.input, output: outputField.input,
      cached: cachedField.input, applyBtn, saveBtn,
    };
    applyBtn.addEventListener("click", () => applyModelRate());
    form.addEventListener("submit", event => {
      event?.preventDefault?.();
      saveCostPolicy();
    });
    details.addEventListener("toggle", () => {
      if (details.open) ensureCostPolicy();
    });
    return details;
  }

  function trends(d) {
    const box = $("opsTrendData");
    if ($("opsService").children.length <= 1) {
      for (const key of Object.keys(d.service_availability)) {
        const option = element("option", "", labels[key]);
        option.value = key;
        $("opsService").append(option);
      }
      d.error_types.forEach(k => $("opsError").append(element("option", "", k)));
    }
    const cost = d.cost_estimation || {};
    const costEnabled = cost.enabled === true;
    box.replaceChildren(
      element("p", "", "周期可用率 · " + values(d.service_availability, pct)),
      costNotice(cost),
    );
    const modelHeadings = ["模型", "调用", "Token 用量"];
    if (costEnabled) modelHeadings.push("参考成本");
    table(box, "模型成本分布", modelHeadings, Object.entries(d.by_model || {}).map(([k, v]) => {
      const cells = [k, v.calls, v.tokens];
      if (costEnabled) {
        const entry = (cost.by_model || {})[k];
        cells.push(entry && entry.estimated_cost != null
          ? String(entry.estimated_cost) + " " + (entry.currency || cost.currency || "")
          : "未知");
      }
      return cells;
    }));
    table(box, "场景成本分布", ["场景", "调用", "Token 用量"], Object.entries(d.by_scene || {}).map(([k, v]) =>
      [k === "archived" ? "已归档（场景未知）" : k, v.calls, v.tokens]));
    box.append(buildCostForm());
    table(box, "每小时请求与错误", ["时间", "请求", "成功", "失败"], d.items.map(i =>
      [time(i.timestamp), i.total, i.successes, i.failures]));
    const pages = Math.ceil(d.total / d.page_size);
    $("opsPage").textContent = page + " / " + pages;
    $("opsPrev").disabled = page <= 1;
    $("opsNext").disabled = page >= pages;
  }

  function diagnostics(d) {
    const box = $("opsErrors");
    box.replaceChildren();
    table(box, "异常聚合", ["服务与签名", "首次", "最近", "次数", "范围", "状态", "建议"],
      d.errors.filter(e => $("opsArchived").checked || e.recovery_status !== "archived").map(e =>
        [e.service + " · " + e.error_type + " · " + e.signature, time(e.first_seen), time(e.last_seen),
          e.count, e.affected_scope, labels[e.recovery_status], e.suggestion]));
    table(box, "最近请求", ["追踪 ID", "阶段耗时（ms）", "错误类型"], d.traces.map(t =>
      [t.trace_id, values(t.stages_ms), t.error_type]));
  }


  function backups(d, config) {
    const box = $("opsBackups");
    const { current_revision: current, validation: check, history } = config;
    box.replaceChildren(element("p", "", "WAL 合计 " + size(d.wal_bytes)),
      action("在线备份", { action: "backup" }));
    table(box, "SQLite 审计", ["数据库", "状态", "大小", "WAL"], Object.entries(d.sqlite).map(([k, v]) =>
      [k, v.status, size(v.size_bytes), size(v.wal_bytes)]));
    table(box, "托管备份", ["名称", "大小", "修改时间", "验证", "操作"], d.backups.map(f =>
      [f.name, size(f.size_bytes), time(f.modified_at), f.verified ? "通过" : "失败",
        action("恢复演练", { action: "drill", filename: f.name })]));
    box.append(element("h3", "", "当前配置 · v" + current),
      element("p", "", [check.ok ? "校验通过" : "校验失败", ...check.errors, ...check.warnings].join(" · ")),
      element("p", "meta", "即时生效 · " + check.hot_fields.join("、")));
    const details = element("details");
    details.append(element("summary", "", "需重启项"), element("p", "meta", check.restart_fields.join("、")));
    box.append(details);
    table(box, "变更历史", ["版本", "时间", "范围", "操作"], history.map(h =>
      ["v" + h.revision, time(h.timestamp), h.section, h.revision === current ? "当前版本" :
        action("回滚至 v" + h.revision, { target_revision: h.revision, expected_revision: current, confirm: true },
          "/api/config/rollback")]));
    if (history.length < 2) return;
    const select = (label, index) => {
      const input = element("select");
      input.setAttribute("aria-label", label);
      history.forEach(h => {
        const option = element("option", "", "v" + h.revision);
        option.value = h.revision;
        input.append(option);
      });
      input.selectedIndex = index;
      return input;
    };
    const from = select("起始版本", 1), to = select("结束版本", 0), diff = element("div");
    box.append(row(from, "至", to, button("对比版本", () => run(async request => {
      const result = await request("/api/config/diff?from=" + from.value + "&to=" + to.value);
      return () => {
        diff.replaceChildren();
        table(diff, "字段差异", ["字段", "原值", "新值", "生效方式"], result.changes.map(c =>
          [c.path, JSON.stringify(c.before), JSON.stringify(c.after), c.effect === "hot_reload" ? "即时" : "需重启"]));
      };
    }))), diff);
  }

  async function load(request) {
    if (active === 3) {
      const [files, history] = await Promise.all([request("/api/ops/backups"), request("/api/config/history")]);
      return () => backups(files, history);
    }
    if (active === 2) {
      const data = await request("/api/ops/diagnostics");
      return () => diagnostics(data);
    }
    if (active === 1) {
      const data = await request("/api/ops/trends?range=" + $("opsRange").value +
        "&service=" + encodeURIComponent($("opsService").value) + "&error_type=" +
        encodeURIComponent($("opsError").value) + "&page=" + page + "&page_size=24");
      return () => trends(data);
    }
    const data = await request("/api/ops/overview");
    return () => overview(data);
  }

  function activate(index) {
    if (writing) return;
    active = index;
    tabs.forEach((name, i) => {
      const tab = $("tab" + name);
      tab.setAttribute?.("aria-selected", String(i === index));
      tab.tabIndex = i === index ? 0 : -1;
      $("ops" + name).hidden = i !== index;
    });
  }

  tabs.forEach((name, i) => {
    const tab = $("tab" + name);
    tab.addEventListener("click", () => { activate(i); run(load); });
    tab.addEventListener("keydown", e => {
      const index = { ArrowLeft: (i + 3) % 4, ArrowRight: (i + 1) % 4, Home: 0, End: 3 }[e.key];
      if (index === undefined || writing) return;
      e.preventDefault();
      activate(index);
      $("tab" + tabs[index]).focus();
      run(load);
    });
  });
  for (const key of ["opsService", "opsError", "opsRange", "opsArchived"]) {
    $(key).addEventListener("change", () => { page = 1; run(load); });
  }
  $("opsPrev").addEventListener("click", () => { if (page > 1) page--; run(load); });
  $("opsNext").addEventListener("click", () => { page++; run(load); });
  $("opsRefresh").addEventListener("click", () => run(load));

  function clear() {
    controller?.abort();
    costController?.abort();
    costController = null;
    costLoading = false;
    costPolicy = null;
    costRevision = null;
    costForm = null;
    controller = account = null;
    writing = false;
    last = 0;
    page = 1;
    $("opsArchived").checked = false;
    $("opsPage").textContent = $("opsMsg").textContent = "";
    for (const id of ["opsOverview", "opsTrendData", "opsErrors", "opsBackups"]) $(id).replaceChildren();
    activate(0);
  }
  function refresh(id, force) {
    if (account !== undefined && id !== account) clear();
    account = id;
    if (force || (!controller && active === 0 && Date.now() - last > 30000)) {
      last = Date.now();
      return run(load);
    }
  }
  return { refresh, clear };
})();
