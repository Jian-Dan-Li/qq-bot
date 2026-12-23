const ttsEmotion = document.getElementById("ttsEmotion");
const ttsAux = document.getElementById("ttsAux");
const ttsAudio = document.getElementById("ttsAudio");
const ttsText = document.getElementById("ttsText");
const ttsLang = document.getElementById("ttsLang");
const ttsMsg = document.getElementById("ttsMsg");
const ttsInputs = new Map();
const tuningEdits = new Set();
let audioURL = null;
let ttsBusy = false;
let presetBusy = false;
let presets = {};
let globalPersona = "";
const presetSelect = document.getElementById("presetSelect");
const presetName = document.getElementById("presetName");
const personaMsg = document.getElementById("personaMsg");

for (const [key, label, min, max] of [
  ["top_k", "Top K", 1, 100],
  ["top_p", "Top P", 0.05, 1],
  ["temperature", "温度", 0.1, 2],
  ["repetition_penalty", "重复惩罚", 0.5, 3],
  ["speed_factor", "语速倍率", 0.5, 2],
  ["fragment_interval", "分段间隔（秒）", 0.01, 2],
]) {
  const field = element("label", "", label);
  const input = element("input");
  input.type = "number";
  input.inputMode = key === "top_k" ? "numeric" : "decimal";
  input.min = String(min);
  input.max = String(max);
  input.step = key === "top_k" ? "1" : "any";
  input.addEventListener("input", () => tuningEdits.add(key));
  field.append(input);
  document.getElementById("ttsFields").append(field);
  ttsInputs.set(key, input);
}
ttsAux.addEventListener("change", () => tuningEdits.add("use_aux_refs"));

function setOptions(select, choices, emptyLabel) {
  const previous = select.value;
  select.replaceChildren(groupPolicyOption("", emptyLabel),
    ...choices.map(value => groupPolicyOption(value, value)));
  select.value = choices.includes(previous) ? previous : "";
}

function renderTuning(tuning, defaults) {
  for (const [key, input] of ttsInputs) {
    if (!tuningEdits.has(key)) input.value = String(tuning[key] ?? "");
    if (defaults) input.placeholder = String(defaults[key] ?? "服务默认");
  }
  if (!tuningEdits.has("use_aux_refs")) ttsAux.checked = tuning.use_aux_refs ?? true;
  const badge = document.getElementById("ttsBadge");
  const count = Object.keys(tuning).length;
  badge.textContent = count ? `已覆盖 ${count} 项` : "跟随默认";
  badge.className = count ? "badge badge-ok" : "badge";
}

function clearAudio() {
  if (!audioURL) return;
  ttsAudio.pause();
  ttsAudio.removeAttribute("src");
  ttsAudio.load();
  URL.revokeObjectURL(audioURL);
  audioURL = null;
}
window.addEventListener("pagehide", clearAudio);

function updateEditorControls() {
  for (const control of [ttsAux, ...ttsInputs.values(), ttsText, ttsLang, ttsEmotion,
    ...["ttsPreview", "ttsSave", "ttsReset"].map(id => document.getElementById(id))]) {
    control.disabled = !authenticated || ttsBusy;
  }
  presetName.disabled = presetSelect.disabled = !authenticated || presetBusy;
  document.getElementById("presetSave").disabled = !authenticated || presetBusy;
  for (const id of ["presetApply", "presetDelete"]) {
    document.getElementById(id).disabled = !authenticated || presetBusy || !presetSelect.value;
  }
}

function clearEditors() {
  clearAudio();
  tuningEdits.clear();
  renderTuning({}, {});
  document.getElementById("ttsBadge").textContent = "";
  ttsText.value = ttsLang.value = ttsMsg.textContent = "";
  ttsEmotion.replaceChildren();
  ttsBusy = presetBusy = false;
  presets = {};
  globalPersona = presetName.value = presetSelect.value = "";
  presetSelect.replaceChildren();
  expandedMemory = null;
}

async function editorRequest(path, payload, audio = false) {
  const generation = authGeneration;
  const res = await adminFetch(path, payload ? { method: "POST", body: JSON.stringify(payload) } : {});
  if (generation !== authGeneration) throw new DOMException("已退出", "AbortError");
  const body = audio && res.ok ? await res.blob() : await res.json();
  if (generation !== authGeneration) throw new DOMException("已退出", "AbortError");
  if (!res.ok) throw new Error(body.error || `请求失败 (${res.status})`);
  return body;
}

async function submitTTS(action) {
  if (!authenticated || ttsBusy) return;
  const preview = action === "preview";
  const reset = action === "reset";
  const tuning = {};
  const unset = [];
  if (preview && !ttsText.value.trim()) {
    ttsMsg.textContent = "请先输入试听台词。";
    return;
  }
  if (!reset) {
    for (const [key, input] of ttsInputs) {
      if (input.validity?.valid === false) return input.reportValidity();
      if (preview && !tuningEdits.has(key)) continue;
      if (input.value !== "") tuning[key] = Number(input.value);
      else if (preview) unset.push(key);
    }
    if (!ttsAux.checked || (preview && tuningEdits.has("use_aux_refs"))) tuning.use_aux_refs = ttsAux.checked;
  }
  const generation = authGeneration;
  ttsBusy = true;
  updateEditorControls();
  ttsMsg.className = "msg";
  ttsMsg.textContent = preview ? "正在合成…" : "正在保存…";
  try {
    if (preview) {
      clearAudio();
      const blob = await editorRequest("/api/tts/preview", {
        text: ttsText.value.trim(), emotion: ttsEmotion.value, text_lang: ttsLang.value, tuning,
        ...(unset.length ? { unset } : {}),
      }, true);
      if (generation !== authGeneration) return;
      const url = URL.createObjectURL(blob);
      audioURL = url;
      ttsAudio.src = url;
      ttsMsg.textContent = "合成完成，可用播放器重听。";
      ttsAudio.play().catch(() => {
        if (generation === authGeneration && ttsAudio.src === url) ttsMsg.textContent = "请点击播放器开始试听。";
      });
    } else {
      const data = await editorRequest("/api/tts/tuning", reset ? { reset: true } : { tuning });
      if (generation !== authGeneration) return;
      statusRequest?.abort();
      tuningEdits.clear();
      renderTuning(data.tts_tuning);
      ttsMsg.textContent = reset ? "已恢复默认配置。" : "已保存，下次合成生效。";
    }
  } catch (error) {
    if (generation === authGeneration) {
      ttsMsg.className = "msg err";
      ttsMsg.textContent = error.message;
    }
  } finally {
    if (generation === authGeneration) {
      ttsBusy = false;
      updateEditorControls();
    }
  }
}

document.getElementById("ttsPreview").addEventListener("click", () => submitTTS("preview"));
document.getElementById("ttsSave").addEventListener("click", () => submitTTS("save"));
document.getElementById("ttsReset").addEventListener("click", () => submitTTS("reset"));

function renderPresets(values) {
  presets = values;
  const names = Object.keys(presets);
  setOptions(presetSelect, names, "全局人设");
  const groupSelect = groupPolicyInputs.get("persona_preset");
  if (groupSelect) setOptions(groupSelect, names, "不绑定预设");
}

presetSelect.addEventListener("change", () => {
  const name = presetSelect.value;
  presetName.value = name;
  personaDirty = Boolean(name);
  personaInput.value = name ? presets[name] : globalPersona;
  updateEditorControls();
});

async function submitPreset(action) {
  if (!authenticated || presetBusy) return;
  const name = action === "save" ? presetName.value.trim() : presetSelect.value;
  if (!name) {
    personaMsg.textContent = "请填写预设名称。";
    return;
  }
  if (action === "delete" && !window.confirm(`删除「${name}」？绑定该预设的群将恢复全局人设。`)) return;
  const generation = authGeneration;
  const payload = { action, name };
  if (action === "save") payload.persona = personaInput.value;
  presetBusy = true;
  updateEditorControls();
  personaMsg.className = "msg";
  personaMsg.textContent = "正在更新预设…";
  try {
    const data = await editorRequest("/api/persona-presets", payload);
    if (generation !== authGeneration) return;
    statusRequest?.abort();
    renderPresets(data.persona_presets);
    globalPersona = data.persona;
    presetSelect.value = presetName.value = action === "save" ? name : "";
    personaDirty = action === "save";
    if (!personaDirty) personaInput.value = globalPersona;
    personaMsg.textContent = { save: "预设已保存。", apply: "已应用到全局。", delete: "预设已删除。" }[action];
  } catch (error) {
    if (generation === authGeneration) personaMsg.textContent = error.message;
  } finally {
    if (generation === authGeneration) {
      presetBusy = false;
      updateEditorControls();
    }
  }
}

document.getElementById("presetSave").addEventListener("click", () => submitPreset("save"));
document.getElementById("presetApply").addEventListener("click", () => submitPreset("apply"));
document.getElementById("presetDelete").addEventListener("click", () => submitPreset("delete"));

document.getElementById("saveModeBtn").addEventListener("click", async () => {
  const generation = authGeneration;
  const msgEl = document.getElementById("saveMsg");
  msgEl.className = "msg";
  msgEl.textContent = "正在保存...";
  const desiredMode = selectedMode();
  const prob = Number(probRange.value) / 100.0;
  try {
    const res = await adminFetch("/api/mode", {
      method: "POST",
      body: JSON.stringify({
        account_id: displayedAccountId,
        mode: desiredMode,
        occasional_voice_prob: prob,
        voice_language: voiceLangSelect.value,
        multi_bubble_enabled: Boolean(multiBubbleInput.checked),
      }),
    });
    if (generation !== authGeneration) return;
    const body = await res.json();
    if (generation !== authGeneration) return;
    if (!res.ok) {
      selectModeUI(lastSavedMode);
      multiBubbleInput.checked = lastSavedMultiBubble;
      msgEl.className = "msg err";
      msgEl.textContent = `保存失败 (${res.status})：${body.error || "未知错误"}`;
      return;
    }
    lastSavedMode = body.mode;
    lastSavedMultiBubble = Boolean(body.multi_bubble_enabled);
    msgEl.className = "msg ok";
    msgEl.textContent = `已保存账号 ${body.account_id} 为 ${MODE_LABELS[body.mode] || body.mode}（v${body.version}）`;
    await loadStatus(true);
  } catch (err) {
    if (generation !== authGeneration) return;
    selectModeUI(lastSavedMode);
    multiBubbleInput.checked = lastSavedMultiBubble;
    msgEl.className = "msg err";
    msgEl.textContent = "请求异常：" + err;
  }
});

document.getElementById("savePersonaBtn").addEventListener("click", async () => {
  const generation = authGeneration;
  const msgEl = document.getElementById("personaMsg");
  msgEl.className = "msg";
  msgEl.textContent = "正在保存人设...";
  try {
    const res = await adminFetch("/api/persona", {
      method: "POST",
      body: JSON.stringify({ persona: personaInput.value }),
    });
    if (generation !== authGeneration) return;
    const body = await res.json();
    if (generation !== authGeneration) return;
    if (!res.ok) {
      msgEl.className = "msg err";
      msgEl.textContent = `保存失败 (${res.status})：${body.error || "未知错误"}`;
      return;
    }
    personaDirty = false;
    presetSelect.value = presetName.value = "";
    globalPersona = body.persona;
    updateEditorControls();
    msgEl.className = "msg ok";
    msgEl.textContent = "人设已保存，下一条回复生效。";
  } catch (err) {
    if (generation !== authGeneration) return;
    msgEl.className = "msg err";
    msgEl.textContent = "请求异常：" + err;
  }
});
