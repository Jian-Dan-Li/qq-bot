const opsDashboard = (() => {
  const $ = id => document.getElementById(id);
  const tabs = ["Overview", "Trends", "Diagnostics", "Backups"];
  const labels = { onebot: "OneBot", llm: "模型", tts: "语音", sqlite: "数据库",
    scheduler: "调度器", queue: "队列", budget: "额度", storage: "存储",
    healthy: "正常", warning: "警告", fault: "故障", degraded: "降级", recovering: "恢复中",
    paused: "已暂停", archived: "已归档", resolved: "已恢复", active: "活跃" };
  const pct = n => n == null ? "—" : (100 * n).toFixed(1) + "%";
  const size = n => n == null ? "—" : (n / 1048576).toFixed(2) + " MiB";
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
      row(action(p.paused ? "恢复主动消息" : "暂停主动消息", { paused: !p.paused }, "/api/proactive/pause"),
        check, action("清理过期临时文件", { action: "cleanup_temp" })));
    table(box, "后台任务", ["任务", "状态", "重启次数", "操作"], d.tasks.map(t =>
      [t.name, labels[t.status] || t.status, t.restarts, t.controllable ?
        action(t.paused ? "恢复" : "暂停", { name: t.name, action: t.paused ? "resume" : "pause" },
          "/api/ops/tasks/toggle") : "系统托管"]));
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
    box.replaceChildren(element("p", "", "周期可用率 · " + values(d.service_availability, pct)));
    for (const [label, data] of [["模型", d.by_model], ["场景", d.by_scene]]) {
      table(box, label + "成本分布", [label, "调用", "Token 用量"], Object.entries(data).map(([k, v]) => [k === "archived" ? "已归档（场景未知）" : k, v.calls, v.tokens]));
    }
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
