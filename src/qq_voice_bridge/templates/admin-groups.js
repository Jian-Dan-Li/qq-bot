const GROUP_POLICY_FIELDS = {
  muted: { label: "静音", on: "静音", off: "正常" },
  keyword_enabled: { label: "关键词唤醒" },
  chime_enabled: { label: "主动插话" },
  chime_cooldown_sec: { label: "插话冷却（秒）", min: 0 },
  chime_prob: { label: "插话概率（0–1）", min: 0, max: 1 },
  chime_min_msgs: { label: "插话最少消息数", min: 1, step: 1 },
  other_cooldown_sec: { label: "普通回复冷却（秒）", min: 0 },
  vip_cooldown_sec: { label: "VIP 回复冷却（秒）", min: 0 },
  repeat_enabled: { label: "+1 复读" },
  repeat_cooldown_sec: { label: "复读冷却（秒）", min: 0 },
  poke_enabled: { label: "拍一拍回复" },
  summary_enabled: { label: "群聊总结" },
  llm_route: { label: "模型路由", options: { default: "云端 API", agy: "Antigravity" } },
  long_memory_enabled: { label: "长期事实记忆" },
  bilibili_enabled: { label: "B 站链接解析" },
  image_gen_enabled: { label: "允许群内生图" },
  persona_preset: { label: "本群专属人设" },
  persona: { label: "自定义人设" },
};
const GROUP_POLICY_PRESET = {
  muted: false, keyword_enabled: false, chime_enabled: false, other_cooldown_sec: 120,
  repeat_enabled: false, poke_enabled: false,
};
const groupPolicyGroup = document.getElementById("groupPolicyGroup");
const groupPolicyFields = document.getElementById("groupPolicyFields");
const groupPolicyBadge = document.getElementById("groupPolicyBadge");
const groupPolicyMsg = document.getElementById("groupPolicyMsg");
const groupPolicyPreset = document.getElementById("groupPolicyPreset");
const groupPolicyMute = document.getElementById("groupPolicyMute");
const groupPolicyReset = document.getElementById("groupPolicyReset");
const groupPolicySave = document.getElementById("groupPolicySave");
const groupPolicyInputs = new Map();
let groupPolicyIds = [];
let groupPolicyDefaults = {};
let groupPolicies = {};
let groupPolicyDirty = false;
let groupPolicySaving = false;

const digestEnabled = document.getElementById("digestEnabled");
const digestTime = document.getElementById("digestTime");
const digestTarget = document.getElementById("digestTarget");
const digestRecipient = document.getElementById("digestRecipient");
const digestMin = document.getElementById("digestMin");
const digestTrigger = document.getElementById("digestTrigger");
const digestStatus = document.getElementById("digestStatus");
const digestInputs = [digestEnabled, digestTime, digestTarget, digestRecipient, digestMin];
let digestRecipients = [];
let digestResults = {};
let digestOnline = false;
let digestBusy = false;

function renderDigest(overrides) {
  const values = { ...groupPolicyDefaults, ...overrides };
  digestEnabled.checked = values.digest_enabled ?? false;
  digestTime.value = values.digest_time ?? "23:00";
  digestTarget.value = values.digest_target ?? "group";
  digestMin.value = String(values.digest_min_msgs ?? 15);
  digestRecipient.replaceChildren();
  if (groupPolicyGroup.value) {
    digestRecipient.append(groupPolicyOption("", digestRecipients.length ? "默认 " + digestRecipients[0] : "白名单为空"),
      ...digestRecipients.map(id => groupPolicyOption(id, id)));
  }
  digestRecipient.value = values.digest_private_qq ?? "";
}

function updateDigestControls(disabled) {
  const group = groupPolicyGroup.value;
  const privateOnly = digestTarget.value === "private";
  document.getElementById("digestPanel").hidden = !group;
  document.getElementById("digestRecipientRow").hidden = !privateOnly;
  for (const input of digestInputs) input.disabled = disabled;
  digestRecipient.disabled = disabled || !privateOnly;
  const result = digestResults[group];
  const unavailable = privateOnly
    ? (!digestRecipients.length || digestRecipient.selectedIndex === -1)
    : groupPolicies[group]?.muted;
  digestTrigger.disabled = Boolean(disabled || groupPolicyDirty || !digestOnline || unavailable || result?.status === "queued");
  digestStatus.textContent = !group ? "" : digestBusy ? "正在提交…"
    : groupPolicyDirty ? "请先保存本群策略再试发"
    : unavailable ? (privateOnly ? "请配置有效的私聊接收人" : "本群已静音")
    : result ? [result.date, result.reason].filter(Boolean).join(" · ")
    : digestOnline ? "暂无日报记录" : "在线授权后可试发";
}

function collectDigest(policy) {
  for (const input of [digestTime, digestMin]) {
    if (input.validity?.valid === false) {
      input.reportValidity();
      return false;
    }
  }
  if (digestTarget.value === "private" && (!digestRecipients.length || digestRecipient.selectedIndex === -1)) {
    groupPolicyMsg.textContent = "请选择白名单中的私聊接收人。";
    return false;
  }
  const values = {
    digest_enabled: digestEnabled.checked, digest_time: digestTime.value, digest_target: digestTarget.value,
    digest_private_qq: digestTarget.value === "private" ? digestRecipient.value : "",
    digest_min_msgs: Number(digestMin.value),
  };
  for (const [key, value] of Object.entries(values)) {
    if (value !== groupPolicyDefaults[key]) policy[key] = value;
  }
  return true;
}

for (const input of digestInputs) {
  input.addEventListener("input", () => {
    groupPolicyDirty = true;
    updateGroupPolicyControls();
  });
}

digestTrigger.addEventListener("click", async () => {
  if (digestTrigger.disabled || digestBusy) return;
  const group = groupPolicyGroup.value;
  const privateQq = digestRecipient.value || digestRecipients[0];
  const expectedTarget = digestTarget.value === "private" ? `private:${privateQq}` : "group";
  const recipient = digestTarget.value === "private" ? "私聊 " + privateQq : "群 " + group;
  if (!window.confirm(`立即将群 ${group} 的日报发到${recipient}？`)) return;
  const generation = authGeneration;
  digestBusy = true;
  updateGroupPolicyControls();
  try {
    const res = await adminFetch("/api/group-digest/trigger", {
      method: "POST", body: JSON.stringify({ group_id: group, expected_target: expectedTarget }),
    });
    if (generation !== authGeneration) return;
    const data = await res.json();
    if (generation !== authGeneration) return;
    if (!res.ok) throw new Error(data.error || "试发失败");
    statusRequest?.abort();
    statusRequest = null;
    digestResults[group] = { status: data.status, reason: "已排队，等待生成" };
    groupPolicyMsg.textContent = "";
  } catch (error) {
    if (generation === authGeneration) groupPolicyMsg.textContent = error.message || "试发失败";
  } finally {
    if (generation === authGeneration) {
      digestBusy = false;
      updateGroupPolicyControls();
    }
  }
});

function groupPolicyOption(value, label) {
  const option = element("option", "", label);
  option.value = value;
  return option;
}

function updateGroupPolicyControls() {
  groupPolicyGroup.disabled = !authenticated || groupPolicySaving || digestBusy || !groupPolicyIds.length;
  const disabled = groupPolicyGroup.disabled || !groupPolicyIds.includes(groupPolicyGroup.value);
  for (const control of [groupPolicyPreset, groupPolicyMute, groupPolicyReset, groupPolicySave,
    ...groupPolicyInputs.values()]) {
    control.disabled = disabled;
  }
  updateDigestControls(disabled);
}

function renderGroupPolicyBadge() {
  const groupId = groupPolicyGroup.value;
  const overrides = groupPolicies[groupId] ?? {};
  const muted = overrides.muted ?? groupPolicyDefaults.muted;
  const customized = Object.keys(overrides).length > 0;
  groupPolicyBadge.className = "badge" + (muted ? " badge-warn" : customized ? " badge-ok" : "");
  groupPolicyBadge.textContent = groupId ? (muted ? "已静音" : customized ? "已自定义" : "跟随全局") : "";
}

function renderGroupPolicyForm() {
  groupPolicyInputs.clear();
  groupPolicyFields.replaceChildren();
  const groupId = groupPolicyGroup.value;
  if (groupId) {
    const overrides = groupPolicies[groupId] ?? {};
    for (const [key, field] of Object.entries(GROUP_POLICY_FIELDS)) {
      const row = element("label", "group-policy-field");
      const defaultValue = groupPolicyDefaults[key];
      const input = element(key === "persona" ? "textarea" : field.min === undefined ? "select" : "input");
      if (key === "persona_preset") {
        setOptions(input, Object.keys(presets), "不绑定预设");
      } else if (key === "persona") {
        input.placeholder = "留空继承全局";
        input.maxLength = 2000;
      } else if (field.options) {
        const defaultLabel = field.options[defaultValue] ?? String(defaultValue ?? "");
        input.append(
          groupPolicyOption("", `全局 · ${defaultLabel}`),
          ...Object.entries(field.options).map(([val, lbl]) => groupPolicyOption(val, lbl)),
        );
      } else if (field.min === undefined) {
        const on = field.on ?? "开启";
        const off = field.off ?? "关闭";
        input.append(groupPolicyOption("", `全局 · ${defaultValue ? on : off}`),
          groupPolicyOption("true", on), groupPolicyOption("false", off));
      } else {
        input.type = "number";
        input.min = String(field.min);
        input.step = String(field.step ?? "any");
        if (field.max !== undefined) input.max = String(field.max);
        input.placeholder = `全局 ${defaultValue}`;
      }
      input.value = Object.hasOwn(overrides, key) ? String(overrides[key]) : "";
      input.addEventListener("input", () => {
        groupPolicyDirty = true;
        updateGroupPolicyControls();
        if (key === "persona_preset" && input.value) groupPolicyInputs.get("persona").value = "";
        if (key === "persona" && input.value.trim()) groupPolicyInputs.get("persona_preset").value = "";
      });
      row.append(element("span", "", field.label), input);
      groupPolicyFields.append(row);
      groupPolicyInputs.set(key, input);
    }
  }
  groupPolicyDirty = false;
  renderDigest(groupPolicies[groupId]);
  renderGroupPolicyBadge();
  updateGroupPolicyControls();
}

function renderGroupPolicies(data) {
  if (groupPolicySaving || digestBusy) return;
  const previousRecipients = digestRecipients;
  digestRecipients = data.allowed_private_qq ?? [];
  digestResults = { ...data.digest_status };
  digestOnline = data.session?.connected && data.session.authorized && !data.demo_mode;
  const previousId = groupPolicyGroup.value;
  const previousOverrides = groupPolicies[previousId];
  const previousDefaults = groupPolicyDefaults;
  const ids = (data.allowed_group_ids ?? []).filter(id => typeof id === "string" && /^[0-9]+$/.test(id));
  groupPolicyDefaults = data.group_policy_defaults ?? {};
  groupPolicies = data.group_policies ?? {};
  if (JSON.stringify(ids) !== JSON.stringify(groupPolicyIds)) {
    groupPolicyIds = ids;
    groupPolicyGroup.replaceChildren(...ids.map(id => groupPolicyOption(id, id)));
    groupPolicyGroup.value = ids.includes(previousId) ? previousId : (ids[0] ?? "");
  }
  if (!ids.length) groupPolicyMsg.textContent = "群白名单为空，请先配置允许的群号。";
  if (previousId !== groupPolicyGroup.value) {
    if (ids.length) groupPolicyMsg.textContent = "";
    renderGroupPolicyForm();
  } else if (!groupPolicyDirty && (
    JSON.stringify(previousOverrides) !== JSON.stringify(groupPolicies[previousId])
    || JSON.stringify(previousRecipients) !== JSON.stringify(digestRecipients)
    || JSON.stringify(previousDefaults) !== JSON.stringify(groupPolicyDefaults)
  )) {
    renderGroupPolicyForm();
  } else {
    renderGroupPolicyBadge();
    updateGroupPolicyControls();
  }
}

function clearGroupPolicies() {
  digestBusy = false;
  digestOnline = false;
  digestResults = {};
  digestRecipients = [];
  groupPolicyIds = [];
  groupPolicyDefaults = {};
  groupPolicies = {};
  groupPolicySaving = false;
  groupPolicyGroup.replaceChildren();
  groupPolicyGroup.value = "";
  groupPolicyMsg.textContent = "";
  renderGroupPolicyForm();
}

groupPolicyGroup.addEventListener("change", () => {
  groupPolicyMsg.textContent = "";
  renderGroupPolicyForm();
});

function fillGroupPolicyPreset(values, message) {
  if (groupPolicySave.disabled) return;
  for (const [key, value] of Object.entries(values)) {
    groupPolicyInputs.get(key).value = String(value);
  }
  groupPolicyDirty = true;
  updateGroupPolicyControls();
  groupPolicyMsg.textContent = message;
}

groupPolicyPreset.addEventListener("click", () => fillGroupPolicyPreset(
  GROUP_POLICY_PRESET, "已填入低打扰预设，确认后点击「保存本群策略」。"
));
groupPolicyMute.addEventListener("click", () => fillGroupPolicyPreset(
  { muted: true }, "已选中静音，保存后暂停本群自动回复。"
));

async function saveGroupPolicy(reset) {
  if (groupPolicySave.disabled) return;
  const generation = authGeneration;
  const groupId = groupPolicyGroup.value;
  const policy = {};
  if (!reset) {
    if (!collectDigest(policy)) return;
    for (const [key, input] of groupPolicyInputs) {
      if (input.validity?.valid === false) {
        input.reportValidity();
        groupPolicyMsg.textContent = `请检查「${GROUP_POLICY_FIELDS[key].label}」的数值。`;
        return;
      }
      if (input.value !== "") {
        if (key === "persona" || key === "persona_preset") policy[key] = input.value.trim();
        else if (GROUP_POLICY_FIELDS[key].options) policy[key] = input.value;
        else policy[key] = GROUP_POLICY_FIELDS[key].min === undefined ? input.value === "true" : Number(input.value);
      }
    }
  }
  groupPolicySaving = true;
  updateGroupPolicyControls();
  groupPolicyMsg.textContent = "正在保存…";
  try {
    const response = await adminFetch("/api/group-policy", {
      method: "POST",
      body: JSON.stringify(reset ? { group_id: groupId, reset: true } : { group_id: groupId, policy }),
    });
    if (generation !== authGeneration) return;
    const data = await response.json();
    if (generation !== authGeneration) return;
    if (!response.ok) throw new Error(data.error || "保存失败，请重试。");
    // Prevent an older poll from replacing the settings returned by the write.
    statusRequest?.abort();
    statusRequest = null;
    groupPolicies = data.group_policies;
    renderGroupPolicyForm();
    groupPolicyMsg.textContent = reset ? "已恢复跟随全局。" : "本群策略已保存并生效。";
  } catch (error) {
    if (generation === authGeneration) groupPolicyMsg.textContent = error.message || "保存失败，请重试。";
  } finally {
    if (generation === authGeneration) {
      groupPolicySaving = false;
      updateGroupPolicyControls();
    }
  }
}

groupPolicySave.addEventListener("click", () => saveGroupPolicy(false));
groupPolicyReset.addEventListener("click", () => saveGroupPolicy(true));
