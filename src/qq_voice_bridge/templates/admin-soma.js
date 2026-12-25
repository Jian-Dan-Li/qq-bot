const somaDashboard = (() => {
  const section = document.getElementById("sec-soma");
  const tabs = document.getElementById("somaTabs");
  const content = document.getElementById("somaContent");
  const persona = document.getElementById("somaPersona");
  const accountBadge = document.getElementById("somaAccount");
  const healthBadge = document.getElementById("somaHealth");
  const healthMessage = document.getElementById("somaHealthMessage");
  const message = document.getElementById("somaMessage");
  const refreshButton = document.getElementById("somaRefresh");

  const tabNames = { overview: "状态总览", relations: "关系管理", rhythm: "作息设置",
    params: "人格参数", diagnostics: "决策诊断" };
  const modes = { off: "关闭", shadow: "影子", active: "正式" };
  const chatTypes = { "": "全部", private: "私聊", group: "群聊" };
  const bodyFields = { energy: "精力", sleepiness: "困倦", fatigue: "疲劳", sleep_debt: "睡眠债",
    hunger: "饥饿", thirst: "口渴", stress: "压力", comfort: "舒适度", social_energy: "社交精力" };
  const mindFields = { valence: "愉悦度", arousal: "唤醒度", stability: "稳定性", curiosity: "好奇心",
    security: "安全感", social_need: "社交需求", expression_need: "表达需求" };
  const relationFields = { familiarity: "熟悉度", trust: "信任度", closeness: "亲近度",
    comfort: "舒适度", hurt: "委屈", tension: "紧张" };
  const eventTypes = { planned: "计划", simulated: "模拟", system: "系统" };
  const GLOBAL_POLICY_NOTE = "以下为全局策略，对所有角色生效；当前角色的今日作息请见状态总览";
  const stageLabels = { acquaintance: "初识", warming: "逐渐熟悉", casual: "自然随意",
    close: "比较亲近", familiar: "高度熟悉", bonded: "长期稳定亲近" };
  const tendencyLabels = { clear: "清晰", caring: "关怀", gentle: "柔和", brief: "简练",
    expressive: "有情绪表现", warm: "亲切", restrained: "克制" };
  const voiceLabels = { happy: "开心", neutral: "平静", calm: "平和", caring: "关怀",
    gentle: "柔和", excited: "兴奋", restrained: "克制" };
  const bodyImpactLabels = { sleepy: "困倦", hungry: "饥饿" };
  const deliveryLabels = { ok: "已发送 (ok)", partial: "部分成功 (partial)",
    fallback_text: "已降级为文字 (fallback_text)", uncertain: "回执不确定 (uncertain)",
    failed: "发送失败 (failed)", cancelled: "已取消 (cancelled)", unavailable: "不可用 (unavailable)" };
  const skipLabels = { filtered: "未满足注入条件", disabled: "未启用", repeated: "近期已使用",
    low_salience: "状态影响较弱", shadow: "影子模式仅预演", unavailable: "状态服务不可用" };
  const factorLabels = {
    serious_tech: "严肃或技术话题", caring: "关怀或倾诉", sleepy: "困倦或疲惫",
    low_social_energy: "社交精力偏低", hungry: "饥饿状态", mood: "当前情绪波动",
    low_stability: "情绪稳定性偏低", curious: "好奇倾向", concise: "简洁表达倾向",
    reserved: "内敛克制倾向", relation_acquaintance: "初识阶段关系",
    relation_warming: "逐渐熟悉阶段关系", relation_casual: "自然随意阶段关系",
    relation_close: "比较亲近阶段关系", relation_familiar: "高度熟悉阶段关系",
    relation_bonded: "长期稳定亲近阶段关系",
  };
  const rhythmFields = [
    ["timezone", "时区", "text"], ["weekday_wake", "工作日起床", "time"],
    ["weekday_sleep", "工作日入睡", "time"], ["weekend_wake", "周末起床", "time"],
    ["weekend_sleep", "周末入睡", "time"], ["daily_jitter_minutes", "每日浮动分钟数", "number", 0, 90],
    ["nap_enabled", "启用午休", "checkbox"], ["nap_start", "午休开始", "time"],
    ["nap_duration_minutes", "午休时长（分钟）", "number", 10, 120],
    ["sleep_simulation_mode", "睡眠模拟", { light: "轻度模拟", natural: "自然模拟" }],
  ];
  const params = [
    ["body_intensity", "身体模拟强度", "range", 0, 1.5],
    ["emotion_sensitivity", "情绪敏感程度", "range", 0, 1.5],
    ["emotion_recovery_speed", "情绪恢复速度", "range", .2, 3],
    ["social_need_speed", "社交需求变化速度", "range", .2, 3],
    ["relation_speed", "关系变化速度", "range", .2, 2],
    ["expression_influence", "状态对回复的影响强度", "range", 0, 1],
    ["inject_enabled", "状态注入", "checkbox"], ["voice_emotion_enabled", "语音情绪联动", "checkbox"],
    ["group_state_enabled", "群聊状态", "checkbox"],
  ];

  let account = null;
  let selected = "";
  let tab = "overview";
  let chatType = "";
  let search = "";
  let page = 1;
  let visible = false;
  let timer = null;
  let request = null;
  let sequence = 0;
  let writing = false;
  let dirty = false;
  let latestRevision = null;
  let pendingConfirm = null;
  const tabButtons = new Map();

  function clearConfirm() {
    if (pendingConfirm?.node?.parentNode) pendingConfirm.node.parentNode.removeChild(pendingConfirm.node);
    pendingConfirm = null;
  }

  function sortedUnique(list) {
    return Array.from(new Set((Array.isArray(list) ? list : []).map(String))).sort();
  }

  function canonicalRollout(cfg) {
    return JSON.stringify({
      scope_mode: cfg.scope_mode || "global",
      fallback_mode: cfg.fallback_mode || "off",
      active_private_users: sortedUnique(cfg.active_private_users),
      active_personas: sortedUnique(cfg.active_personas),
      active_groups: sortedUnique(cfg.active_groups),
    });
  }

  function canonicalPolicy(fields, values) {
    const out = {};
    for (const [key, , kind] of fields) {
      const raw = values[key];
      if (kind === "checkbox") out[key] = Boolean(raw);
      else if (kind === "number" || kind === "range") {
        const num = Number(raw);
        out[key] = Number.isFinite(num) ? Number(num.toFixed(6)) : String(raw ?? "").trim();
      } else {
        out[key] = String(raw ?? "").trim();
      }
    }
    return JSON.stringify(out);
  }

  function buildRolloutPreview(globalMode, groupEnabled, draft, rolloutInvalid) {
    const users = sortedUnique(draft.active_private_users).length;
    const personas = sortedUnique(draft.active_personas).length;
    const configuredGroups = sortedUnique(draft.active_groups).length;
    const effGroups = groupEnabled ? configuredGroups : 0;
    const scopeMode = draft.scope_mode || "global";
    const fallback = draft.fallback_mode === "shadow" ? "影子运行" : "关闭";
    const entryText = "配置条目：私聊 " + users + " 个、群聊 " + effGroups + " 个" +
      (!groupEnabled && configuredGroups ? "（已选 " + configuredGroups + " 个但群聊总开关已关闭）" : "") +
      "、指定角色 " + personas + " 个（交叉条目不代表去重人数）。";
    let modeText;
    if (globalMode === "off") {
      modeText = "全局策略当前为关闭，保存名单暂不会触发正式注入。";
    } else if (rolloutInvalid) {
      modeText = "原灰度配置存在异常，保存本次合法配置后将恢复按所选范围生效。";
    } else if (globalMode === "shadow") {
      modeText = (users || effGroups || personas)
        ? "全局影子模式下，仅上述指定条目正式启用，其余会话保持影子运行。"
        : "全局影子模式下未勾选指定条目，全部会话保持影子运行。";
    } else if (scopeMode === "scoped") {
      modeText = (users || effGroups || personas)
        ? "全局正式模式下仅上述指定条目正式启用，未纳入目标将" + fallback + "。"
        : "全局正式模式下已启用指定范围且名单为空，当前账号所有会话将" + fallback + "。";
    } else {
      modeText = groupEnabled
        ? "全局正式且未限范围，当前账号所有会话将正式启用。"
        : "全局正式且未限范围，当前账号私聊全部正式启用（群聊总开关已关闭）。";
    }
    return "影响预览：" + entryText + modeText;
  }

  function openConfirmDialog({ title, lines, confirmLabel, onConfirm, revision }) {
    clearConfirm();
    const box = element("div", "soma-confirm-dialog");
    box.setAttribute("role", "alertdialog");
    box.setAttribute("aria-modal", "true");
    box.append(element("h3", "", title));
    const ul = element("ul", "soma-confirm-list");
    for (const line of lines) ul.append(element("li", "", line));
    const actions = element("div", "soma-actions");
    const cancelBtn = button("取消", () => {
      clearConfirm();
      notice(message, "已取消操作。");
    });
    const okBtn = button(confirmLabel, () => {
      if (!pendingConfirm || pendingConfirm.submitting) return;
      const snap = pendingConfirm;
      if (!authenticated || snap.authGen !== authGeneration || snap.account !== account ||
          (snap.revision !== null && latestRevision !== null && snap.revision !== latestRevision)) {
        clearConfirm();
        notice(message, "账号、认证或配置版本已变化，已取消旧确认操作，请刷新后重试。", true);
        return;
      }
      snap.submitting = true;
      okBtn.disabled = cancelBtn.disabled = true;
      clearConfirm();
      return onConfirm();
    }, "primary");
    actions.append(cancelBtn, okBtn);
    box.append(ul, actions);
    pendingConfirm = { account, authGen: authGeneration, revision: revision ?? latestRevision, submitting: false, node: box };
    if (typeof content.prepend === "function") content.prepend(box);
    else content.children.unshift(box);
  }

  function activeModeConfirmLines(status, policy) {
    const cfg = status.rollout || {};
    const groupEnabled = policy.policy?.group_state_enabled !== false;
    const scopeMode = cfg.scope_mode || "global";
    const users = sortedUnique(cfg.active_private_users).length;
    const personas = sortedUnique(cfg.active_personas).length;
    const groups = groupEnabled ? sortedUnique(cfg.active_groups).length : 0;
    const isGlobalUnrestricted = !status.rollout_invalid && scopeMode !== "scoped";
    const lines = [
      "当前操作属于全局运行模式设置，对所有机器人账号生效。",
      isGlobalUnrestricted
        ? "即将正式启用 Soma。未设置灰度限制的机器人账号及会话可能全部受到影响。"
        : "当前账号已配置指定范围灰度（私聊 " + users + " 个、群聊 " + groups + " 个、指定角色 " + personas +
          " 个），但未设置灰度限制的其他机器人账号仍可能进入正式模式。",
      groupEnabled
        ? "符合条件的私聊与群聊会话将正式注入 Soma 状态。"
        : "群聊状态总开关当前关闭，仅符合条件的私聊会话会正式注入 Soma 状态。",
      "正式启用可能改变模型回复语气、语音情绪倾向与少量上下文 Token 消耗。",
    ];
    if (status.rollout_invalid) {
      lines.splice(1, 0, "当前检测到灰度配置异常，切换后受影响范围仍将安全降级为影子模式，直到修复灰度配置。");
    }
    return lines;
  }

  function rolloutExpansionReasons(status, policy, nextDraft) {
    const globalMode = policy.policy?.mode || "off";
    if (globalMode === "off") return [];
    const groupEnabled = policy.policy?.group_state_enabled !== false;
    const prev = status.rollout || {};
    const prevScope = prev.scope_mode || "global";
    const nextScope = nextDraft.scope_mode || "global";
    const prevUsers = new Set(sortedUnique(prev.active_private_users));
    const nextUsers = sortedUnique(nextDraft.active_private_users);
    const prevPersonas = new Set(sortedUnique(prev.active_personas));
    const nextPersonas = sortedUnique(nextDraft.active_personas);
    const prevGroups = new Set(sortedUnique(prev.active_groups));
    const nextGroups = sortedUnique(nextDraft.active_groups);
    const reasons = [];
    if (status.rollout_invalid) {
      if (globalMode === "active" && nextScope === "global") {
        reasons.push("修复异常灰度配置并设为全局模式，当前账号所有符合条件的会话将正式启用 Soma。");
      } else if (nextUsers.length || nextPersonas.length || (groupEnabled && nextGroups.length)) {
        reasons.push("修复异常灰度配置后，所选配置条目将从异常降级恢复为正式启用。");
      }
      return reasons;
    }
    if (globalMode === "active" && prevScope === "scoped" && nextScope === "global") {
      reasons.push("即将把当前账号从“指定范围灰度”切换为“全局模式”，正式启用范围将扩大至全部会话。");
    }
    if (globalMode === "active" && prevScope === "scoped" && nextScope === "scoped" &&
        prev.fallback_mode === "off" && nextDraft.fallback_mode === "shadow") {
      reasons.push("未纳入目标的回退模式将从“关闭”调整为“影子运行”（不注入提示词，但会开始计算状态）。");
    }
    const addedUsers = nextUsers.filter(id => !prevUsers.has(id));
    const addedPersonas = nextPersonas.filter(id => !prevPersonas.has(id));
    const addedGroups = groupEnabled ? nextGroups.filter(id => !prevGroups.has(id)) : [];
    if (addedUsers.length) reasons.push("新增 " + addedUsers.length + " 个正式启用私聊对象。");
    if (addedGroups.length) reasons.push("新增 " + addedGroups.length + " 个正式启用群聊。");
    if (addedPersonas.length) reasons.push("新增 " + addedPersonas.length + " 个正式启用指定角色。");
    return reasons;
  }

  function button(label, action, className = "secondary") {
    const el = element("button", className, label);
    el.type = "button";
    el.addEventListener("click", action);
    return el;
  }

  function block(title) {
    const el = element("section", "soma-block");
    el.append(element("h3", "", title));
    return el;
  }

  function badge(label, style = "") {
    return element("span", "badge" + (style ? " badge-" + style : ""), label);
  }

  function notice(node, value, error = false) {
    node.className = "msg" + (error ? " err" : "");
    node.textContent = value;
    node.hidden = !value;
  }

  function renderHealth(health) {
    const state = health?.corrupt_detected ? "corrupt" : health?.status;
    const labels = { ok: "运行正常", uninitialized: "尚未初始化", disabled: "模拟关闭",
      degraded: "存储降级", stopped: "已停止", corrupt: "存储损坏" };
    healthBadge.textContent = labels[state] || "";
    healthBadge.hidden = !labels[state];
    healthBadge.className = "badge" + (state === "ok" ? " badge-ok" :
      state === "degraded" || state === "corrupt" ? " badge-warn" : "");
    const code = typeof health?.code === "string" && health.code ? "（代码：" + health.code + "）" : "";
    notice(healthMessage, state === "corrupt" ? "角色状态数据库损坏，暂时无法读取已保存的数据。" :
      state === "degraded" ? "角色状态存储降级" + code + "，存储暂不可用，已暂停正式注入。" : "", state !== "ok" && state !== "disabled" && Boolean(labels[state]));
  }

  function clock(ts, timezone, full = false) {
    if (!Number.isFinite(ts) || ts <= 0) return "—";
    let date = new Date(ts * 1000);
    const offset = /^(?:UTC)?([+-])(\d{1,2})(?::([0-5]\d))?$/.exec(timezone);
    if (offset) {
      date = new Date(ts * 1000 + (offset[1] === "-" ? -1 : 1) *
        (Number(offset[2]) * 60 + Number(offset[3] || 0)) * 60000);
      timezone = "UTC";
    }
    const options = { timeZone: timezone, hour: "2-digit", minute: "2-digit", hourCycle: "h23" };
    if (full) Object.assign(options, { month: "2-digit", day: "2-digit" });
    try {
      return new Intl.DateTimeFormat("zh-CN", options).format(date);
    } catch {
      return "—";
    }
  }

  function minute(value) {
    if (!Number.isInteger(value)) return "—";
    return String(Math.floor(value / 60)).padStart(2, "0") + ":" + String(value % 60).padStart(2, "0");
  }

  function facts(entries) {
    const list = element("dl", "soma-facts");
    for (const [label, value] of entries) {
      const row = element("div", "");
      row.append(element("dt", "", label), element("dd", "", String(value ?? "—")));
      list.append(row);
    }
    return list;
  }

  function meterGroup(title, fields, values) {
    const group = block(title);
    for (const [key, label] of Object.entries(fields)) {
      const row = element("div", "soma-meter-row");
      const value = Number(values[key]);
      const head = element("div", "soma-meter-label");
      const suffix = key === "sleep_debt" ? " 小时" : "";
      head.append(element("span", "", label), element("span", "meta",
        Number.isFinite(value) ? [String(Math.round(value * 10) / 10) + suffix, values.levels?.[key]].filter(Boolean).join(" · ") : "—"));
      const meter = element("meter", "soma-meter");
      meter.min = key === "valence" ? -100 : 0;
      meter.max = key === "sleep_debt" ? 24 : 100;
      meter.value = Number.isFinite(value) ? value : 0;
      meter.setAttribute("aria-label", label);
      row.append(head, meter);
      group.append(row);
    }
    return group;
  }

  function segments(options, value, label, select) {
    const list = element("div", "soma-segments");
    list.setAttribute("role", "group");
    list.setAttribute("aria-label", label);
    for (const [key, text] of Object.entries(options)) {
      const option = button(text, () => select(key));
      option.setAttribute("aria-pressed", String(key === value));
      list.append(option);
    }
    return list;
  }

  function selectField(labelText, options, value) {
    const label = element("label", "soma-field");
    const select = element("select", "");
    for (const [key, text] of Object.entries(options)) {
      const opt = element("option", "", text);
      opt.value = key;
      select.append(opt);
    }
    select.value = value;
    label.append(element("span", "", labelText), select);
    return { label, select };
  }

  function checkGroup(title, values, selectedValues, textFor) {
    const group = element("div", "soma-check-group");
    group.append(element("p", "meta", title));
    const list = element("div", "soma-check-list");
    const checks = [];
    for (const value of values) {
      const label = element("label", "soma-toggle soma-check-option");
      const input = element("input", "");
      input.type = "checkbox";
      input.value = value;
      input.checked = selectedValues.includes(value);
      label.append(input, element("span", "", textFor(value)));
      list.append(label);
      checks.push([value, input]);
    }
    if (!values.length) list.append(element("p", "meta", "暂无可选白名单目标。"));
    group.append(list);
    return { node: group, checks };
  }

  function rolloutForm(status, policy) {
    const cfg = status.rollout || {};
    const baselineDraft = {
      scope_mode: cfg.scope_mode || "global",
      fallback_mode: cfg.fallback_mode || "off",
      active_private_users: sortedUnique(cfg.active_private_users),
      active_personas: sortedUnique(cfg.active_personas),
      active_groups: sortedUnique(cfg.active_groups),
    };
    const baselineSnapshot = canonicalRollout(baselineDraft);
    const scope = selectField("启用范围", { global: "全局模式", scoped: "指定范围灰度" }, baselineDraft.scope_mode);
    const fallback = selectField("未纳入目标的回退模式", { off: "关闭", shadow: "影子" }, baselineDraft.fallback_mode);
    const privateGroup = checkGroup("指定私聊对象（仅限授权白名单）", cfg.allowed_private_qq || [],
      baselineDraft.active_private_users, value => value);
    const personaGroup = checkGroup("指定角色", (status.personas || []).map(item => item.persona_id),
      baselineDraft.active_personas,
      value => (status.personas || []).find(item => item.persona_id === value)?.label || value);
    const groupGroup = checkGroup("指定群聊（仅限授权白名单）", cfg.allowed_group_ids || [],
      baselineDraft.active_groups, value => "群 " + value);
    const preview = element("p", "meta soma-rollout-preview");
    preview.setAttribute("role", "status");
    const chosen = checks => checks.filter(([, input]) => input.checked).map(([value]) => value);
    const currentDraft = () => ({
      scope_mode: scope.select.value,
      fallback_mode: fallback.select.value,
      active_private_users: chosen(privateGroup.checks),
      active_personas: chosen(personaGroup.checks),
      active_groups: chosen(groupGroup.checks),
    });
    const syncRolloutState = () => {
      const draft = currentDraft();
      dirty = canonicalRollout(draft) !== baselineSnapshot;
      preview.textContent = buildRolloutPreview(
        policy.policy?.mode || "off", policy.policy?.group_state_enabled !== false, draft, Boolean(status.rollout_invalid),
      );
    };
    for (const select of [scope.select, fallback.select]) {
      select.addEventListener("input", syncRolloutState);
      select.addEventListener("change", syncRolloutState);
    }
    for (const group of [privateGroup, personaGroup, groupGroup]) {
      for (const [, input] of group.checks) {
        input.addEventListener("input", syncRolloutState);
        input.addEventListener("change", syncRolloutState);
      }
    }
    preview.textContent = buildRolloutPreview(
      policy.policy?.mode || "off", policy.policy?.group_state_enabled !== false, baselineDraft, Boolean(status.rollout_invalid),
    );
    const form = element("form", "soma-rollout-form");
    const row = element("div", "soma-form-grid");
    row.append(scope.label, fallback.label);
    const save = element("button", "primary", "保存灰度范围");
    save.type = "submit";
    form.append(row, privateGroup.node, personaGroup.node, groupGroup.node, preview, save);
    form.addEventListener("submit", event => {
      event.preventDefault();
      const draft = currentDraft();
      const payload = {
        ...draft,
        expected_revision: status.rollout_revision ?? policy.revision,
      };
      const globalCorrupt = Boolean(status.scope_info?.rollout_global_invalid);
      const reasons = rolloutExpansionReasons(status, policy, draft);
      if (globalCorrupt) {
        openConfirmDialog({
          title: "确认重置异常的全局灰度配置",
          lines: [
            "当前全局灰度配置结构异常，系统已自动降级阻止正式注入。",
            "确认后将以本次配置重置整体灰度结构，其他未配置的账号将不再处于全局异常降级状态。",
            ...reasons,
            preview.textContent,
          ],
          confirmLabel: "确认重置并保存",
          revision: payload.expected_revision,
          onConfirm: () => mutate("rollout", { ...payload, confirm_reset_corrupt: true }),
        });
        return;
      }
      if (reasons.length) {
        openConfirmDialog({
          title: "确认扩大 Soma 正式启用范围",
          lines: [
            ...reasons,
            preview.textContent,
            "正式启用可能改变模型回复语气、语音情绪倾向与上下文消耗。",
          ],
          confirmLabel: "确认保存范围",
          revision: payload.expected_revision,
          onConfirm: () => mutate("rollout", payload),
        });
        return;
      }
      return mutate("rollout", payload);
    });
    const details = element("details", "soma-rollout");
    if (status.rollout_invalid) details.open = true;
    const summary = element("summary", "", "小范围灰度启用");
    details.append(summary, form);
    return details;
  }

  function renderOverview(status, policy) {
    const health = status.health || {};
    const scopeInfo = status.scope_info || null;
    const globalMode = scopeInfo?.global_mode || policy.policy?.mode || "off";
    const rolloutInvalid = Boolean(status.rollout_invalid || scopeInfo?.rollout_invalid);
    const personaMode = scopeInfo?.current_persona_mode || status.effective_mode || "";
    const personaModeLabel = scopeInfo?.current_persona_mode_label ||
      (personaMode === "per_session" ? "按会话生效" : modes[personaMode] || personaMode);
    const banner = element("div", "soma-banner");
    banner.setAttribute("role", "status");
    banner.append(element("h3", "", "生效范围摘要"),
      element("p", "soma-scope-summary", status.effective_scope_summary || scopeInfo?.summary || "尚未读取生效范围。"));
    const scopeModeLabel = rolloutInvalid ? "异常降级（阻止正式注入）" :
      scopeInfo?.account_scope_mode === "scoped" ? "指定范围灰度" : "全局模式";
    const fallbackLabel = { off: "关闭", shadow: "影子", active: "正式" }[scopeInfo?.fallback_mode] ||
      (globalMode === "shadow" ? "影子" : globalMode === "off" ? "关闭" : "正式");
    const entrySummary = scopeInfo
      ? ("私聊 " + scopeInfo.active_private_count + " 个 · 群聊 " + scopeInfo.active_group_count + " 个" +
          (!scopeInfo.group_state_enabled && scopeInfo.configured_group_count
            ? "（群聊总开关已关）" : "") +
          " · 指定角色 " + scopeInfo.active_persona_count + " 个")
      : "—";
    if (scopeInfo) {
      banner.append(facts([
        ["全局模式", modes[globalMode] || globalMode],
        ["当前账号灰度", scopeModeLabel],
        ["当前角色状态", personaModeLabel || "—"],
        ["正式启用条目", entrySummary],
        ["其他会话回退", fallbackLabel],
      ]));
      if (scopeInfo.active_private_count || scopeInfo.active_group_count || scopeInfo.active_persona_count) {
        banner.append(element("p", "meta", "说明：正式启用数量按配置条目统计，角色与私聊/群聊条目存在交叉时不代表去重用户数。"));
      }
    } else if (personaMode) {
      banner.append(badge("当前角色：" + personaModeLabel, personaMode === "active" ? "ok" : ""));
    }
    if (rolloutInvalid) {
      banner.append(element("p", "soma-degraded-reason",
        "灰度配置异常（" + (status.rollout_error_reason || scopeInfo?.rollout_error_reason || "invalid_rollout") +
        "）：受影响范围已安全降级为影子模式并阻止正式注入，请在下方重新保存灰度配置修复。"));
    }
    if (status.inactive_reason) {
      banner.append(element("p", "soma-inactive-reason", "未生效原因：" + status.inactive_reason));
    }
    if (health.status === "degraded" || health.db_ok === false) {
      banner.append(element("p", "soma-degraded-reason",
        "存储降级提示：" + (health.code || health.status || "degraded") + "，当前结果可能不完整且暂停正式注入。"));
    }
    const hasActiveTargets = Boolean(status.has_active_targets ?? scopeInfo?.has_active_targets ?? (globalMode === "active"));
    if (hasActiveTargets && globalMode !== "off") {
      const quickBar = element("div", "soma-actions soma-quick-off");
      quickBar.append(
        element("p", "meta", scopeInfo?.quick_off_hint || "当前存在正式启用对象，切换到关闭模式可停止全部 Soma 状态注入。"),
        button("全部关闭（Off）", () => mutate("mode", { mode: "off", expected_revision: policy.revision }), "danger"),
      );
      banner.append(quickBar);
    }
    const modeBar = segments(modes, policy.policy.mode, "角色状态模式", mode => {
      if (mode === policy.policy.mode) return;
      if (mode === "active") {
        openConfirmDialog({
          title: "确认正式启用 Soma",
          lines: activeModeConfirmLines(status, policy),
          confirmLabel: "确认正式启用",
          revision: policy.revision,
          onConfirm: () => mutate("mode", { mode: "active", expected_revision: policy.revision }),
        });
        return;
      }
      return mutate("mode", { mode, expected_revision: policy.revision });
    });
    const highlight = block(status.current_activity || "当前活动");
    const chips = element("div", "soma-actions");
    chips.append(badge(status.body.asleep ? "睡眠中" : "清醒"), badge(status.mind.primary_emotion, "ok"));
    if (status.mind.secondary_emotion) chips.append(badge(status.mind.secondary_emotion));
    if (status.mind.intensity_label) chips.append(badge("情绪强度" + status.mind.intensity_label));
    highlight.append(chips, element("p", "", status.summary), facts([
      ["当地时间", clock(status.now_ts, status.timezone) + " · " + status.timezone],
      ["状态更新", clock(status.updated_at, status.timezone, true)],
      ["下一活动", clock(status.next_transition_at, status.timezone) + " · " + (status.next_activity || "—")],
    ]));
    const maintenance = block("健康与资源维护");
    maintenance.append(facts([
      ["健康代码", health.code || health.status || "—"],
      ["存储异常代码", health.last_error || "无"],
      ["上次状态推进时间", clock(status.last_advanced_at, status.timezone, true)],
      ["后台周期检查时间", clock(health.last_tick_at, status.timezone, true)],
      ["角色", health.persona_count ?? "—"],
      ["关系", health.relation_count ?? "—"],
      ["临时心境", health.chat_state_count ?? "—"],
      ["事件", health.event_count ?? "—"],
      ["待处理失效", health.pending_invalidations ?? 0],
    ]), element("p", "meta",
      "资源汇总：角色 " + (health.persona_count ?? "—") + " / 关系 " + (health.relation_count ?? "—") +
      " / 临时心境 " + (health.chat_state_count ?? "—") + " / 事件 " + (health.event_count ?? "—")));
    const meters = element("div", "soma-columns");
    meters.append(meterGroup("身体状态", bodyFields, status.body), meterGroup("心境状态", mindFields, status.mind));
    const rhythm = block("今日作息");
    const plan = status.rhythm_plan;
    rhythm.append(facts([
      ["日期", plan.date_key + (plan.is_weekend ? " · 周末" : " · 工作日")],
      ["起床", minute(plan.wake_minute)], ["入睡", minute(plan.sleep_minute)],
      ["午休", plan.nap_enabled ? minute(plan.nap_start_minute) + "–" + minute(plan.nap_end_minute) : "关闭"],
    ]));
    const rows = element("ul", "soma-list");
    for (const activity of plan.activities || []) {
      const row = element("li", "");
      row.append(element("span", "meta", minute(activity.start_minute) + "–" + minute(activity.end_minute)),
        element("span", "", activity.activity), badge(eventTypes[activity.kind]));
      rows.append(row);
    }
    rhythm.append(rows);
    if (status.timeline?.length) {
      const history = element("ul", "soma-list");
      for (const event of status.timeline.slice(0, 8)) {
        const row = element("li", "");
        row.append(element("span", "meta", clock(event.timestamp, status.timezone, true)),
          element("span", "", event.activity), badge(eventTypes[event.event_type]));
        history.append(row);
      }
      rhythm.append(element("h3", "", "近期生活事件"), history);
    }
    content.replaceChildren(banner, modeBar, highlight, maintenance, meters, rhythm, rolloutForm(status, policy));
  }

  function confirmed(prompt, route, values) {
    if (window.confirm(prompt)) return mutate(route, { ...values, confirm: true });
  }

  function renderRelations(data, status) {
    const filters = segments(chatTypes, chatType, "会话类型", value => {
      chatType = value;
      page = 1;
      return load();
    });
    const form = element("form", "soma-actions");
    const input = element("input", "soma-search");
    input.type = "search";
    input.maxLength = 128;
    input.value = search;
    input.placeholder = "搜索关系";
    input.setAttribute("aria-label", "按关系标签或会话编号搜索");
    const submit = element("button", "", "搜索");
    submit.type = "submit";
    form.append(input, submit);
    form.addEventListener("submit", event => {
      event.preventDefault();
      search = input.value.trim();
      page = 1;
      return load();
    });
    const reset = button("清空当前范围关系", () => confirmed(
      "仅清空当前筛选范围的关系（当前角色：" + (status.persona_label || selected) + "，会话类型：" +
      chatTypes[chatType] + "；搜索条件不限制清空范围，不影响其他角色或其他账号）。确认继续？",
      "relations/reset", { persona_id: selected, chat_type: chatType, expected_revision: data.revision },
    ), "danger");
    reset.disabled = (!search && data.total === 0) || data.health?.db_ok === false;
    const nav = element("div", "soma-actions");
    const prev = button("上一页", () => { page -= 1; return load(); });
    const next = button("下一页", () => { page += 1; return load(); });
    const pages = Math.max(1, Math.ceil(data.total / data.page_size));
    prev.disabled = data.page <= 1;
    next.disabled = data.page >= pages;
    nav.append(prev, element("span", "meta", data.page + " / " + pages + " 页 · " + data.total + " 条"), next);
    const caption = element("p", "meta soma-decay-caption",
      "数值已按当前时间实时衰减（读取时间 " + clock(data.decayed_at, status.timezone, true) + "）");
    const rows = element("div", "soma-records");
    for (const item of data.items) {
      const row = block(item.target_label);
      row.className += " soma-record";
      const stageText = item.stage_label || stageLabels[item.stage_code] || "";
      const head = element("div", "soma-actions");
      head.append(badge(chatTypes[item.chat_type]), badge(stageText || "初识", "ok"));
      row.append(head);
      if (item.stage_desc) row.append(element("p", "meta", item.stage_desc));
      row.append(element("p", "meta", "数值已按当前时间实时衰减"), facts([
        ...Object.entries(relationFields).map(([key, label]) => [label, Math.round(item[key])]),
        ["最近互动", clock(item.last_interaction, status.timezone, true)],
        ["有效互动次数", item.interaction_count], ["有效计分次数", item.scored_count ?? 0],
      ]), button("重置关系", () => confirmed(
        "仅重置当前单条关系，不影响其他用户或群聊。确认重置「" + item.target_label + "」？", "relations/reset", {
          persona_id: selected, target_key: item.target_key, chat_type: item.chat_type, expected_revision: item.revision,
        }), "danger"));
      rows.append(row);
    }
    if (!data.items.length) rows.append(element("p", "meta", data.health?.db_ok === false ?
      "暂时无法读取关系。" : "没有符合条件的关系。"));
    content.replaceChildren(filters, form, caption, reset, rows, nav);
  }

  function policyForm(data, fields, saveLabel, status = null) {
    const form = element("form", "soma-policy");
    const grid = element("div", "soma-form-grid");
    const controls = [];
    const baselineSnapshot = canonicalPolicy(fields, data.policy || {});
    const readValues = () => {
      const current = {};
      for (const [key, input, kind] of controls) {
        current[key] = kind === "checkbox" ? input.checked : input.value;
      }
      return current;
    };
    const syncPolicyDirty = () => {
      dirty = canonicalPolicy(fields, readValues()) !== baselineSnapshot;
    };
    for (const [key, name, kind, min, max] of fields) {
      const isSelect = typeof kind === "object";
      const label = element("label", "soma-field");
      const input = element(isSelect ? "select" : "input", "");
      label.append(element("span", "", name));
      if (isSelect) {
        for (const [value, title] of Object.entries(kind)) {
          const opt = element("option", "", title);
          opt.value = value;
          input.append(opt);
        }
      } else {
        input.type = kind;
      }
      if (kind === "checkbox") {
        label.className += " soma-toggle";
        input.checked = data.policy[key];
      } else {
        input.required = true;
        input.value = String(data.policy[key]);
      }
      if (kind === "number" || kind === "range") {
        input.min = min;
        input.max = max;
        input.step = kind === "range" ? "any" : "1";
      }
      if (key === "timezone") {
        input.maxLength = 128;
        input.placeholder = "Asia/Shanghai";
      }
      label.append(input);
      if (kind === "range") {
        const hint = element("span", "meta");
        const readout = () => {
          hint.textContent = input.value + " · 默认 " + (data.defaults?.[key] ?? "—");
          syncPolicyDirty();
        };
        hint.textContent = input.value + " · 默认 " + (data.defaults?.[key] ?? "—");
        input.addEventListener("input", readout);
        label.append(hint);
      } else {
        input.addEventListener("input", syncPolicyDirty);
      }
      input.addEventListener("change", syncPolicyDirty);
      controls.push([key, input, kind, min, max]);
      grid.append(label);
    }
    const actions = element("div", "soma-actions");
    const save = element("button", "primary", saveLabel);
    save.type = "submit";
    actions.append(save, button("恢复默认", () => confirmed("确认恢复全部角色状态设置的默认值？（默认运行模式将回到关闭状态）", "policy", {
      reset_defaults: true, expected_revision: data.revision,
    })));
    form.append(element("p", "meta soma-global-note", GLOBAL_POLICY_NOTE), grid, actions);
    form.addEventListener("submit", event => {
      event.preventDefault();
      const patch = {};
      for (const [key, input, kind, min, max] of controls) {
        const raw = input.value.trim();
        const numeric = kind === "number" || kind === "range";
        const value = kind === "checkbox" ? input.checked : numeric ? Number(raw) : raw;
        if (input.validity?.valid === false || (kind !== "checkbox" && !raw) ||
            (numeric && (!Number.isFinite(value) || value < min || value > max ||
              (kind === "number" && !Number.isInteger(value)))) ||
            (kind === "time" && !/^([01]\d|2[0-3]):[0-5]\d$/.test(raw)) ||
            (key === "timezone" && !/^(?:[A-Za-z][\w+-]*(?:\/[A-Za-z0-9_+-]+)*|(?:UTC)?[+-]\d{1,2}(?::[0-5]\d)?)$/.test(raw))) {
          notice(message, "请检查表单中的时间、时区和数值。", true);
          return;
        }
        patch[key] = value;
      }
      const expandLines = [];
      const globalMode = data.policy?.mode || "off";
      const scopeInfo = status?.scope_info || null;
      const rollout = status?.rollout || {};
      const hasGroupTargets = sortedUnique(rollout.active_groups).length > 0 ||
        (globalMode === "active" && (rollout.scope_mode || "global") !== "scoped");
      if (globalMode !== "off" && !status?.rollout_invalid &&
          data.policy?.group_state_enabled === false && patch.group_state_enabled === true && hasGroupTargets) {
        expandLines.push("开启“群聊状态”后，符合条件的群聊会话将开始正式启用 Soma。");
      }
      if (globalMode !== "off" && !status?.rollout_invalid &&
          data.policy?.inject_enabled === false && patch.inject_enabled === true &&
          (scopeInfo ? scopeInfo.has_active_targets : globalMode === "active")) {
        expandLines.push("开启“状态注入”后，当前正式启用范围内的会话将开始向模型注入 Soma 辅助状态。");
      }
      if (expandLines.length) {
        openConfirmDialog({
          title: "确认扩大 Soma 生效范围",
          lines: [...expandLines, "此项为全局策略，可能改变模型回复语气与上下文消耗。"],
          confirmLabel: "确认保存",
          revision: data.revision,
          onConfirm: () => mutate("policy", { policy: patch, expected_revision: data.revision }),
        });
        return;
      }
      return mutate("policy", { policy: patch, expected_revision: data.revision });
    });
    return form;
  }

  function renderRhythm(data, status) {
    const operations = element("div", "soma-actions soma-state-actions");
    const values = { persona_id: selected, expected_revision: status.revision };
    const regenerate = button("重新生成今日作息", () => confirmed("确认重新生成今天的作息？", "rhythm/regenerate", values));
    const reset = button("重置身体与心境", () => confirmed("确认重置该角色的身体、心境和今日作息？", "state/reset", values), "danger");
    regenerate.disabled = reset.disabled = status.health.db_ok === false;
    operations.append(regenerate, reset);
    content.replaceChildren(policyForm(data, rhythmFields, "保存作息", status), operations);
  }

  function yesNo(value) {
    return value ? "是" : "否";
  }

  function factorText(value) {
    const tags = Array.isArray(value) ? value : typeof value === "string" ? value.split(",") : [];
    const labels = tags.filter(Boolean).map(tag => factorLabels[tag] || tag);
    return labels.length ? labels.join("、") : "无";
  }

  function renderDiagnostics(data, status) {
    const rows = data.decisions.map(item => {
      const row = block(clock(item.timestamp, status.timezone, true));
      row.className += " soma-record";
      const head = element("div", "soma-actions");
      const modeLabel = { shadow: "影子模式", active: "正式模式", off: "关闭模式" }[item.mode] || item.mode || "未知模式";
      const resultText = deliveryLabels[item.delivery_result] || item.delivery_result || "—";
      head.append(badge(modeLabel), badge(resultText,
        ["failed", "cancelled", "partial", "fallback_text", "uncertain"].includes(item.delivery_result) ? "warn" : "ok"));
      const shadow = block("Shadow 预计生效");
      shadow.append(facts([
        ["预计注入", yesNo(item.would_inject)],
        ["预计语音", voiceLabels[item.would_use_voice_hint] || item.would_use_voice_hint || "无"],
        ["预计表达倾向",
          tendencyLabels[item.would_expression_tendency] || item.would_expression_tendency || "—"],
        ["预计身体摘要",
          bodyImpactLabels[item.would_body_summary] || item.would_body_summary || "—"],
        ["预计关系阶段",
          stageLabels[item.would_relation_summary] || item.would_relation_summary || "—"],
        ["候选 Token（估算）", item.estimated_candidate_tokens ?? 0],
      ]));
      const active = block("Active 实际生效");
      active.append(facts([
        ["实际注入", yesNo(item.actual_injected)],
        ["实际 Token（估算）", item.actual_tokens ?? 0],
      ]));
      const impact = block("影响因素与跳过原因");
      impact.append(facts([
        ["影响因素", factorText(item.factors)],
        ["意图", DIALOGUE_INTENT_LABELS[item.intent] || item.intent || "—"],
        ["主情绪", item.primary_emotion || "—"],
        ["发送结果", resultText],
        ["跳过原因", skipLabels[item.skip_reason] || item.skip_reason || "—"],
      ]));
      row.append(head, shadow, active, impact);
      return row;
    });
    content.replaceChildren(...(rows.length ? rows : [element("p", "meta", "暂无决策记录。")]));
  }

  function cancelRequest() {
    sequence += 1;
    request?.abort();
    request = null;
    writing = false;
  }

  function context() {
    cancelRequest();
    const controller = new AbortController();
    request = controller;
    const id = sequence;
    const generation = authGeneration;
    const scope = { account, selected, tab };
    return {
      ...scope,
      controller,
      current: () => authenticated && generation === authGeneration && id === sequence &&
        !controller.signal.aborted && account === scope.account && selected === scope.selected && tab === scope.tab,
    };
  }

  async function fetchSoma(ctx, path, body) {
    const response = await adminFetch("/api/soma/" + path, {
      headers: { "X-Soma-Account": ctx.account },
      signal: ctx.controller.signal,
      ...(body ? { method: "POST", body: JSON.stringify(body) } : {}),
    });
    if (!response.ok) {
      let detail = "";
      try {
        const errBody = await response.json();
        if (typeof errBody?.error === "string") detail = errBody.error;
      } catch {
        detail = "";
      }
      const err = new Error(response.status === 409 ? "conflict" : "request");
      err.detail = detail;
      throw err;
    }
    return response.json();
  }

  function renderScope(status) {
    selected = status.persona_id;
    const options = status.personas.map(item => {
      const option = element("option", "", item.label === "历史角色" ? item.label + " · " + item.persona_id : item.label);
      option.value = item.persona_id;
      return option;
    });
    persona.replaceChildren(...options);
    persona.value = selected;
    persona.disabled = false;
  }

  async function load({ automatic = false, keepMessage = false } = {}) {
    if (!account || !authenticated || writing || dirty || (automatic && (document.hidden || request))) return;
    const ctx = context();
    const query = ctx.selected ? "?persona_id=" + encodeURIComponent(ctx.selected) : "";
    if (!automatic && !keepMessage) notice(message, "正在读取角色状态…");
    try {
      const status = await fetchSoma(ctx, "status" + query);
      if (!ctx.current() || status.account_id !== ctx.account ||
          (ctx.selected && status.persona_id !== ctx.selected)) return;
      const scoped = "?persona_id=" + encodeURIComponent(status.persona_id);
      let detail;
      if (ctx.tab === "relations") {
        detail = await fetchSoma(ctx, "relations" + scoped + "&chat_type=" + chatType +
          "&search=" + encodeURIComponent(search) + "&page=" + page);
      } else if (ctx.tab === "diagnostics") {
        detail = await fetchSoma(ctx, "diagnostics" + scoped);
      } else {
        detail = await fetchSoma(ctx, "policy");
      }
      if (!ctx.current() || (detail.account_id !== undefined &&
          (detail.account_id !== ctx.account || detail.persona_id !== status.persona_id))) return;
      clearConfirm();
      latestRevision = detail.revision ?? status.rollout_revision ?? status.revision ?? null;
      renderScope(status);
      renderHealth(detail.health || status.health);
      if (ctx.tab === "overview") renderOverview(status, detail);
      else if (ctx.tab === "relations") renderRelations(detail, status);
      else if (ctx.tab === "rhythm") renderRhythm(detail, status);
      else if (ctx.tab === "params") content.replaceChildren(policyForm(detail, params, "保存参数", status));
      else renderDiagnostics(detail, status);
      if (!keepMessage) notice(message, "");
      return true;
    } catch (error) {
      if (ctx.current()) {
        if (error.message === "conflict") dirty = false;
        notice(message, error.message === "conflict" ?
          "账号或版本冲突（409），请刷新后重试。" : "读取角色状态失败，请刷新重试。", true);
      }
      return false;
    } finally {
      if (request === ctx.controller) request = null;
    }
  }

  async function mutate(route, body) {
    if (!authenticated || !account || writing) return;
    const ctx = context();
    writing = true;
    notice(message, "正在保存…");
    try {
      await fetchSoma(ctx, route, body);
      if (!ctx.current()) return;
      dirty = false;
      writing = false;
      if (route === "relations/reset") page = 1;
      notice(message, "已保存。");
      await load({ keepMessage: true });
    } catch (error) {
      if (ctx.current()) {
        if (error.message === "conflict") {
          dirty = false;
          writing = false;
          notice(message, "版本冲突（409），正在刷新最新状态，请核对后重试。", true);
          const refreshed = await load({ keepMessage: true });
          if (refreshed) notice(message, "版本冲突（409），已刷新最新状态，请核对后重试。", true);
        } else {
          notice(message, error.detail || "操作失败，请刷新后重试。", true);
        }
      }
    } finally {
      if (request === ctx.controller) {
        request = null;
        writing = false;
      }
    }
  }

  function updateTabs() {
    for (const [key, el] of tabButtons) {
      el.setAttribute("aria-selected", String(tab === key));
      el.tabIndex = tab === key ? 0 : -1;
      el.disabled = !account;
    }
    content.setAttribute?.("aria-labelledby", "soma-tab-" + tab);
  }

  function selectTab(key) {
    if (key === tab || !account) return;
    if (dirty) {
      if (!window.confirm("当前有未保存的修改，切换页签将丢弃这些修改。确定继续吗？")) return;
      dirty = false;
    }
    clearConfirm();
    tab = key;
    updateTabs();
    content.replaceChildren();
    return load();
  }

  for (const [key, name] of Object.entries(tabNames)) {
    const control = button(name, () => selectTab(key));
    control.id = "soma-tab-" + key;
    control.setAttribute("role", "tab");
    control.setAttribute("aria-controls", "somaContent");
    control.addEventListener("keydown", event => {
      const keys = Object.keys(tabNames);
      const index = keys.indexOf(key);
      const targets = { ArrowLeft: keys[(index + keys.length - 1) % keys.length],
        ArrowRight: keys[(index + 1) % keys.length], Home: keys[0], End: keys.at(-1) };
      if (!Object.hasOwn(targets, event.key)) return;
      event.preventDefault();
      selectTab(targets[event.key]);
      tabButtons.get(targets[event.key]).focus();
    });
    tabButtons.set(key, control);
    tabs.append(control);
  }

  function clear() {
    clearConfirm();
    cancelRequest();
    if (timer !== null) clearInterval(timer);
    timer = null;
    account = null;
    selected = "";
    tab = "overview";
    dirty = false;
    latestRevision = null;
    chatType = search = "";
    page = 1;
    persona.replaceChildren();
    persona.disabled = refreshButton.disabled = true;
    accountBadge.hidden = true;
    accountBadge.textContent = "";
    renderHealth(null);
    notice(message, "");
    content.replaceChildren();
    updateTabs();
  }

  function open() {
    if (!account || !authenticated || document.hidden || timer !== null) return;
    timer = setInterval(() => {
      if (visible && !dirty && tab === "overview" && document.activeElement !== persona &&
          !content.contains?.(document.activeElement)) {
        load({ automatic: true });
      }
    }, 15000);
    if (!request && !selected && !dirty) return load();
  }

  function syncAccount(next) {
    if (next !== account) {
      clear();
      account = next;
      accountBadge.hidden = !account;
      accountBadge.textContent = account ? "账号 " + account : "";
      refreshButton.disabled = !account;
      updateTabs();
    }
    if (!account && authenticated && !message.textContent) notice(message, "等待已授权的在线账号。");
    if (visible) return open();
  }

  persona.addEventListener("change", () => {
    if (!account || selected === persona.value) return;
    if (dirty) {
      if (!window.confirm("当前有未保存的修改，切换角色将丢弃这些修改。确定继续吗？")) {
        persona.value = selected;
        return;
      }
      dirty = false;
    }
    clearConfirm();
    cancelRequest();
    selected = persona.value;
    page = 1;
    content.replaceChildren();
    renderHealth(null);
    return load();
  });
  refreshButton.addEventListener("click", () => {
    if (writing || request) return;
    if (dirty) {
      if (!window.confirm("当前有未保存的修改，刷新将丢弃这些修改。确定继续吗？")) return;
      dirty = false;
    }
    return load();
  });
  document.querySelector?.('a[href="#sec-soma"]')?.addEventListener("click", () => {
    visible = true;
    return open();
  });
  if (typeof IntersectionObserver === "function") {
    new IntersectionObserver(entries => {
      visible = entries.some(entry => entry.isIntersecting);
      if (visible) open();
    }).observe(section);
  }
  updateTabs();
  return { clear, syncAccount };
})();
