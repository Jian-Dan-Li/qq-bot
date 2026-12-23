const dialogueModeSelect = document.getElementById("dialogueModeSelect");
const dialogueConcisenessSelect = document.getElementById("dialogueConcisenessSelect");
const dialogueEmotionEnabled = document.getElementById("dialogueEmotionEnabled");
const dialogueEmotionIntensity = document.getElementById("dialogueEmotionIntensity");
const dialogueBubblePref = document.getElementById("dialogueBubblePref");
const dialogueStickerFreq = document.getElementById("dialogueStickerFreq");
const dialoguePolicySaveBtn = document.getElementById("dialoguePolicySaveBtn");
const dialoguePolicyResetBtn = document.getElementById("dialoguePolicyResetBtn");
const dialogueDecisionsRefreshBtn = document.getElementById("dialogueDecisionsRefreshBtn");
const dialoguePolicyMsg = document.getElementById("dialoguePolicyMsg");
const dialogueModeBadge = document.getElementById("dialogueModeBadge");
const dialogueDecisionsBody = document.getElementById("dialogueDecisionsBody");

const DIALOGUE_INTENT_LABELS = {
  casual_chat: "普通闲聊",
  greeting: "打招呼",
  sharing_daily: "分享日常",
  emotional_venting: "情绪倾诉",
  seeking_comfort: "寻求安慰",
  teasing_joke: "吐槽玩笑",
  serious_question: "认真提问",
  study_tech: "学习技术",
  short_ack: "简短确认",
  farewell: "结束对话",
};
const DIALOGUE_EMOTION_LABELS = {
  calm: "平静",
  happy: "开心",
  surprised: "惊讶",
  curious: "疑惑",
  serious: "认真",
  caring: "关心",
};
const DIALOGUE_LENGTH_LABELS = {
  very_short: "极简",
  short: "简短",
  medium: "适中",
  detailed: "详尽",
};
const DIALOGUE_FLAG_LABELS = {
  opening: "避重复开头",
  ending_question: "避反问收尾",
  template_phrase: "去客服套话",
  catchphrase: "减口头禅",
  answered_question: "避重复追问",
  sticker_category: "避连发同表情",
};

let dialogueBusy = false;
let dialogueRequest = null;
let dialogueDirty = false;

function updateDialogueControls() {
  const ready = Boolean(authenticated && !dialogueBusy);
  const rawMode = dialogueModeSelect.value === "raw";
  dialogueModeSelect.disabled = !ready;
  dialogueConcisenessSelect.disabled = !ready || rawMode;
  dialogueEmotionEnabled.disabled = !ready || rawMode;
  dialogueEmotionIntensity.disabled = !ready || rawMode || !dialogueEmotionEnabled.checked;
  dialogueBubblePref.disabled = !ready || rawMode;
  dialogueStickerFreq.disabled = !ready;
  dialoguePolicySaveBtn.disabled = !ready;
  dialoguePolicyResetBtn.disabled = !ready;
  dialogueDecisionsRefreshBtn.disabled = !ready;
}

function renderDialoguePolicy(policy) {
  if (!policy || typeof policy !== "object") return;
  dialogueModeSelect.value = policy.mode === "raw" ? "raw" : "natural";
  dialogueConcisenessSelect.value = policy.conciseness || "balanced";
  dialogueEmotionEnabled.checked = policy.emotion_enabled !== false;
  dialogueEmotionIntensity.value = policy.emotion_intensity || "normal";
  dialogueBubblePref.value = policy.multi_bubble_preference || "auto";
  dialogueStickerFreq.value = policy.sticker_frequency || "normal";
  if (dialogueModeBadge) {
    dialogueModeBadge.textContent = dialogueModeSelect.value === "raw" ? "原始模式" : "自然对话";
    dialogueModeBadge.className = dialogueModeSelect.value === "raw" ? "badge" : "badge badge-ok";
  }
  dialogueDirty = false;
  updateDialogueControls();
}

function formatDecisionTime(ts) {
  if (typeof ts !== "number" || !Number.isFinite(ts) || ts <= 0) return "-";
  try {
    const d = new Date(ts * 1000);
    const hh = String(d.getHours()).padStart(2, "0");
    const mm = String(d.getMinutes()).padStart(2, "0");
    const ss = String(d.getSeconds()).padStart(2, "0");
    return `${hh}:${mm}:${ss}`;
  } catch {
    return "-";
  }
}

function stackedCell(label, text) {
  const td = element("td", "", text);
  td.setAttribute("data-label", label);
  return td;
}

function renderDialogueDecisions(decisions) {
  if (!dialogueDecisionsBody) return;
  const list = Array.isArray(decisions) ? decisions : [];
  if (!list.length) {
    dialogueDecisionsBody.replaceChildren(emptyRow(5, "暂无策略决策记录"));
    return;
  }
  const rows = list.slice(0, 30).map(item => {
    const scope = item.chat_type === "group" ? "群聊" : item.chat_type === "private" ? "私聊" : "其他";
    const modeTag = item.mode === "raw" ? "原始" : "自然";
    const intentText = DIALOGUE_INTENT_LABELS[item.intent] || String(item.intent || "-");
    const emoText = DIALOGUE_EMOTION_LABELS[item.emotion] || String(item.emotion || "平静");
    const lenText = DIALOGUE_LENGTH_LABELS[item.length_tier] || String(item.length_tier || "简短");
    const reasons = [
      `长度:${lenText}`,
      `记忆:${item.memory_mode === "injected" ? "已融入" : "未注入"}`,
      `气泡:${item.bubble_plan || "auto"}`,
      `表情:${item.sticker_gate || "normal"}`,
    ];
    if (Array.isArray(item.anti_repeat_flags) && item.anti_repeat_flags.length) {
      const mapped = item.anti_repeat_flags.map(f => DIALOGUE_FLAG_LABELS[f] || String(f));
      reasons.push(`去重:${mapped.join("/")}`);
    }
    const tr = element("tr");
    tr.append(
      stackedCell("时间", formatDecisionTime(item.timestamp)),
      stackedCell("场景", `${scope} · ${modeTag}`),
      stackedCell("意图", intentText),
      stackedCell("情绪", emoText),
      stackedCell("策略依据", reasons.join("；")),
    );
    return tr;
  });
  dialogueDecisionsBody.replaceChildren(...rows);
}

function clearDialogueUI() {
  dialogueRequest?.abort();
  dialogueRequest = null;
  dialogueBusy = false;
  dialogueDirty = false;
  if (dialoguePolicyMsg) {
    dialoguePolicyMsg.className = "msg";
    dialoguePolicyMsg.textContent = "";
  }
  if (dialogueModeBadge) {
    dialogueModeBadge.textContent = "";
    dialogueModeBadge.className = "badge";
  }
  if (dialogueDecisionsBody) {
    dialogueDecisionsBody.replaceChildren(emptyRow(5, "暂无策略决策记录"));
  }
  updateDialogueControls();
}

async function refreshDialoguePanel(syncPolicy = true) {
  if (!authenticated) return;
  const generation = authGeneration;
  dialogueRequest?.abort();
  const controller = new AbortController();
  dialogueRequest = controller;
  try {
    const calls = [];
    if (syncPolicy && !dialogueDirty) {
      calls.push(adminFetch("/api/dialogue/policy", { signal: controller.signal }));
    }
    calls.push(adminFetch("/api/dialogue/decisions", { signal: controller.signal }));
    const responses = await Promise.all(calls);
    if (generation !== authGeneration || controller.signal.aborted) return;
    let decRes = responses[responses.length - 1];
    if (calls.length === 2) {
      const polRes = responses[0];
      if (polRes.ok) {
        const polBody = await polRes.json();
        if (generation !== authGeneration || controller.signal.aborted) return;
        renderDialoguePolicy(polBody.dialogue_policy);
      }
    }
    if (decRes.ok) {
      const decBody = await decRes.json();
      if (generation !== authGeneration || controller.signal.aborted) return;
      renderDialogueDecisions(decBody.decisions);
    }
  } catch (error) {
    if (generation === authGeneration && !controller.signal.aborted && error.name !== "AbortError") {
      dialoguePolicyMsg.className = "msg err";
      dialoguePolicyMsg.textContent = "加载对话策略失败，请稍后刷新。";
    }
  } finally {
    if (dialogueRequest === controller) {
      dialogueRequest = null;
      updateDialogueControls();
    }
  }
}

async function submitDialoguePolicy(reset = false) {
  if (!authenticated || dialogueBusy) return;
  const generation = authGeneration;
  dialogueBusy = true;
  updateDialogueControls();
  dialoguePolicyMsg.className = "msg";
  dialoguePolicyMsg.textContent = reset ? "正在恢复默认策略…" : "正在保存对话策略…";
  const payload = reset
    ? { reset: true }
    : {
        dialogue_policy: {
          mode: dialogueModeSelect.value,
          conciseness: dialogueConcisenessSelect.value,
          emotion_enabled: Boolean(dialogueEmotionEnabled.checked),
          emotion_intensity: dialogueEmotionIntensity.value,
          multi_bubble_preference: dialogueBubblePref.value,
          sticker_frequency: dialogueStickerFreq.value,
        },
      };
  try {
    const res = await adminFetch("/api/dialogue/policy", {
      method: "POST",
      body: JSON.stringify(payload),
    });
    if (generation !== authGeneration) return;
    const body = await res.json();
    if (generation !== authGeneration) return;
    if (!res.ok) {
      dialoguePolicyMsg.className = "msg err";
      dialoguePolicyMsg.textContent = body.error || `保存失败 (${res.status})`;
      return;
    }
    renderDialoguePolicy(body.dialogue_policy);
    dialoguePolicyMsg.className = "msg ok";
    dialoguePolicyMsg.textContent = reset ? "已恢复默认对话策略。" : "对话策略已保存并生效。";
  } catch {
    if (generation === authGeneration) {
      dialoguePolicyMsg.className = "msg err";
      dialoguePolicyMsg.textContent = "保存失败，请重试。";
    }
  } finally {
    if (generation === authGeneration) {
      dialogueBusy = false;
      updateDialogueControls();
    }
  }
}

for (const ctrl of [
  dialogueModeSelect,
  dialogueConcisenessSelect,
  dialogueEmotionEnabled,
  dialogueEmotionIntensity,
  dialogueBubblePref,
  dialogueStickerFreq,
]) {
  ctrl.addEventListener("change", () => {
    dialogueDirty = true;
    updateDialogueControls();
  });
}
dialoguePolicySaveBtn.addEventListener("click", () => submitDialoguePolicy(false));
dialoguePolicyResetBtn.addEventListener("click", () => submitDialoguePolicy(true));
dialogueDecisionsRefreshBtn.addEventListener("click", () => refreshDialoguePanel(false));
