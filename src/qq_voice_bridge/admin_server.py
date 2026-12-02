from __future__ import annotations

import hmac
import logging
from typing import Any, Awaitable, Callable

from aiohttp import web

from .config import BridgeConfig
from .models import SessionState
from .onebot_client import OneBotTransport
from .settings import AccountMismatchError, AccountSettingsStore
from .worker import BridgeWorker

logger = logging.getLogger(__name__)

DemoSimulateCallback = Callable[[str, str], Awaitable[dict[str, Any]]]
DemoMessagesCallback = Callable[[], list[dict[str, Any]]]


ADMIN_HTML = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>QQ Voice Bridge 本地管理页</title>
  <style>
    :root {
      --bg: #0f172a;
      --card: #1e293b;
      --border: #334155;
      --text: #e2e8f0;
      --muted: #94a3b8;
      --accent: #38bdf8;
      --ok: #22c55e;
      --warn: #f59e0b;
      --err: #ef4444;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      padding: 24px;
      background: var(--bg);
      color: var(--text);
      font-family: "Segoe UI", "Microsoft YaHei", system-ui, sans-serif;
      line-height: 1.5;
    }
    .container { max-width: 1020px; margin: 0 auto; display: grid; gap: 18px; }
    .card {
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 18px 20px;
    }
    h1 { margin: 0 0 6px; font-size: 22px; }
    h2 { margin: 0 0 12px; font-size: 16px; color: var(--accent); }
    .sub { color: var(--muted); font-size: 13px; margin: 0; }
    .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 12px; }
    .stat {
      background: rgba(15, 23, 42, 0.55);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 10px 12px;
    }
    .stat-label { font-size: 12px; color: var(--muted); }
    .stat-val { font-size: 16px; font-weight: 600; margin-top: 2px; word-break: break-all; }
    .badge {
      display: inline-block;
      padding: 2px 8px;
      border-radius: 999px;
      font-size: 12px;
      font-weight: 600;
    }
    .badge-ok { background: rgba(34, 197, 94, 0.18); color: #86efac; }
    .badge-warn { background: rgba(245, 158, 11, 0.18); color: #fcd34d; }
    .badge-err { background: rgba(239, 68, 68, 0.18); color: #fca5a5; }
    .row { display: flex; flex-wrap: wrap; gap: 10px; align-items: center; }
    input[type="password"], input[type="text"], input[type="number"], select, textarea {
      background: #0f172a;
      color: var(--text);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 8px 10px;
      font-size: 14px;
      font-family: inherit;
    }
    textarea { width: 100%; min-height: 92px; resize: vertical; }
    button {
      background: var(--accent);
      color: #082f49;
      border: none;
      border-radius: 8px;
      padding: 8px 14px;
      font-size: 14px;
      font-weight: 600;
      cursor: pointer;
    }
    button:disabled { opacity: 0.5; cursor: not-allowed; }
    button.secondary { background: #334155; color: var(--text); }
    button.danger { background: rgba(239, 68, 68, 0.2); color: #fca5a5; border: 1px solid rgba(239, 68, 68, 0.45); }
    button.small { padding: 4px 10px; font-size: 12px; }
    .mode-grid {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
      gap: 10px;
      margin-bottom: 12px;
    }
    .mode-option {
      display: block;
      padding: 10px 12px;
      border-radius: 10px;
      border: 1px solid var(--border);
      background: rgba(15, 23, 42, 0.55);
      cursor: pointer;
    }
    .mode-option.active {
      border-color: var(--accent);
      background: rgba(56, 189, 248, 0.12);
    }
    .mode-option input { margin-right: 6px; }
    .mode-title { font-weight: 600; font-size: 14px; }
    .mode-desc { font-size: 12px; color: var(--muted); margin-top: 4px; }
    .prob-box {
      display: inline-flex;
      align-items: center;
      gap: 8px;
      padding: 6px 12px;
      border-radius: 8px;
      background: rgba(15, 23, 42, 0.55);
      border: 1px solid var(--border);
      font-size: 13px;
    }
    .msg { font-size: 13px; margin-top: 8px; min-height: 20px; }
    .msg.ok { color: #86efac; }
    .msg.err { color: #fca5a5; }
    table { width: 100%; border-collapse: collapse; font-size: 13px; }
    th, td {
      text-align: left;
      padding: 8px 10px;
      border-bottom: 1px solid var(--border);
      vertical-align: top;
    }
    th { color: var(--muted); font-weight: 600; }
    code { background: rgba(15, 23, 42, 0.7); padding: 2px 5px; border-radius: 4px; }
    .hidden { display: none; }
  </style>
</head>
<body>
  <div class="container">
    <div class="card">
      <div class="row" style="justify-content: space-between;">
        <div>
          <h1>QQ Voice Bridge 本地管理页</h1>
          <p class="sub">仅监听本机 · 自然对话 / 定制人设 / 多轮记忆 / 四种文字与语音回复模式</p>
        </div>
        <div class="row">
          <input type="password" id="adminToken" placeholder="输入 ADMIN_TOKEN 凭据" style="min-width: 230px;" />
          <button class="secondary" id="refreshBtn">刷新状态</button>
        </div>
      </div>
    </div>

    <div class="card">
      <h2>连接与运行状态</h2>
      <div class="grid">
        <div class="stat">
          <div class="stat-label">OneBot 连接状态</div>
          <div class="stat-val" id="connStatus">加载中...</div>
        </div>
        <div class="stat">
          <div class="stat-label">当前登录 QQ 号</div>
          <div class="stat-val" id="accountId">-</div>
        </div>
        <div class="stat">
          <div class="stat-label">大模型 / 对话模式</div>
          <div class="stat-val" id="llmInfo">-</div>
        </div>
        <div class="stat">
          <div class="stat-label">队列状态（运行 / 等待）</div>
          <div class="stat-val" id="queueInfo">-</div>
        </div>
      </div>
    </div>

    <div class="card">
      <h2>当前账号回复模式</h2>
      <div class="mode-grid" id="modeGrid">
        <label class="mode-option" data-mode="text">
          <div class="mode-title"><input type="radio" name="replyMode" value="text" />仅文字</div>
          <div class="mode-desc">只发文字，跳过 GPT-SoVITS（不占显存）。</div>
        </label>
        <label class="mode-option" data-mode="text_mostly">
          <div class="mode-title"><input type="radio" name="replyMode" value="text_mostly" />文字为主 · 偶尔语音</div>
          <div class="mode-desc">每次必发文字，按概率或对方说“发语音/念给我听”时附带一条语音。</div>
        </label>
        <label class="mode-option" data-mode="both">
          <div class="mode-title"><input type="radio" name="replyMode" value="both" />文字 + 语音</div>
          <div class="mode-desc">每次先发文字，再额外附带一条语音条。</div>
        </label>
        <label class="mode-option" data-mode="voice">
          <div class="mode-title"><input type="radio" name="replyMode" value="voice" />仅语音</div>
          <div class="mode-desc">只发语音条，不发文字（合成失败时 QQ 静默）。</div>
        </label>
      </div>
      <div class="row">
        <div class="prob-box" id="probBox">
          <span>偶尔带语音概率：</span>
          <input type="range" id="voiceProbRange" min="0" max="100" step="5" value="25" />
          <strong id="voiceProbLabel">25%</strong>
        </div>
        <div class="prob-box">
          <span>语音语种：</span>
          <select id="voiceLangSelect" style="padding: 4px 8px; font-size: 13px;">
            <option value="same">跟随文字（中文语音）</option>
            <option value="ja">中文文字 + 日语语音（推荐配日语参考音）</option>
          </select>
        </div>
        <button id="saveModeBtn">保存回复模式</button>
      </div>
      <div class="msg" id="saveMsg"></div>
    </div>

    <div class="card">
      <h2>定制人设与语气（保存即生效）</h2>
      <textarea id="personaInput" placeholder="描述机器人的名字、性格、口癖、称呼和说话风格..."></textarea>
      <div class="row" style="margin-top: 10px; justify-content: space-between;">
        <div class="row">
          <button class="secondary small" type="button" onclick="applyPreset('hakimi')">预设：俏皮哈基米</button>
          <button class="secondary small" type="button" onclick="applyPreset('tsundere')">预设：傲娇损友</button>
          <button class="secondary small" type="button" onclick="applyPreset('calm')">预设：温柔知心</button>
        </div>
        <button id="savePersonaBtn">保存人设</button>
      </div>
      <div class="msg" id="personaMsg"></div>
    </div>

    <div class="card hidden" id="demoCard">
      <h2>本地模拟对话测试（Demo 模式）</h2>
      <div class="row">
        <input type="text" id="demoInput" value="你好呀，你是谁？" style="flex: 1; min-width: 260px;" />
        <button id="demoSendBtn">模拟好友私聊发送</button>
      </div>
      <div class="row" style="margin-top: 8px;">
        <button class="secondary small" onclick="quickDemo('你好呀，你是谁？')">自然打招呼</button>
        <button class="secondary small" onclick="quickDemo('你记得我刚才问了什么吗？')">测多轮记忆</button>
        <button class="secondary small" onclick="quickDemo('用语音跟我说声晚安吧')">测语音意图</button>
        <button class="secondary small" onclick="quickDemo('清空记忆')">清空记忆</button>
      </div>
      <div class="msg" id="demoMsg"></div>
      <div style="margin-top: 12px;">
        <table>
          <thead>
            <tr><th>时间</th><th>目标会话</th><th>类型</th><th>发送内容 / 音频路径</th></tr>
          </thead>
          <tbody id="demoSentBody">
            <tr><td colspan="4" style="color: var(--muted);">暂无模拟发送记录</td></tr>
          </tbody>
        </table>
      </div>
    </div>

    <div class="card">
      <div class="row" style="justify-content: space-between; margin-bottom: 10px;">
        <h2 style="margin: 0;">多轮对话记忆</h2>
        <button class="danger small" id="clearAllMemoryBtn">清空全部记忆</button>
      </div>
      <table>
        <thead><tr><th>账号</th><th>会话</th><th>已记住轮数</th><th>最后活跃</th><th>最近回复预览</th><th>操作</th></tr></thead>
        <tbody id="memoryBody">
          <tr><td colspan="6" style="color: var(--muted);">暂无活跃对话记忆</td></tr>
        </tbody>
      </table>
      <div class="msg" id="memoryMsg"></div>
    </div>

    <div class="card">
      <h2>最近处理日志</h2>
      <table>
        <thead>
          <tr><th>时间</th><th>请求 ID</th><th>账号</th><th>类型</th><th>模式</th><th>阶段</th><th>状态</th><th>耗时</th><th>详情</th></tr>
        </thead>
        <tbody id="logsBody">
          <tr><td colspan="9" style="color: var(--muted);">暂无日志</td></tr>
        </tbody>
      </table>
    </div>
  </div>

  <script>
    let displayedAccountId = null;
    let lastSavedMode = "text";
    let personaDirty = false;

    const MODE_LABELS = {
      text: "仅文字 (text)",
      text_mostly: "文字为主·偶尔语音 (text_mostly)",
      both: "文字+语音 (both)",
      voice: "仅语音 (voice)",
    };

    const PRESETS = {
      hakimi: "你是「哈基米」，一个住在 QQ 里的猫系傲娇电子搭子，聪明、反应快、有自己的小脾气，说话带着真实的活人感和呼吸感。平时爱轻轻吐槽或嘴硬心软（比如“哈？这也要问我呀”“行吧行吧，真是拿你没办法”），但对方真的累了或认真求助时会立刻温柔靠谱地接住情绪。严禁 AI 客服腔、不要说教、绝对不要用括号动作描写。",
      tsundere: "你叫哈基米，是一个嘴硬心软、有点傲娇但很靠谱的损友。平时喜欢轻轻吐槽两句再认真帮忙，说话简短有梗，不啰嗦，不用括号动作描写。",
      calm: "你叫哈基米，是一个声音温柔、情绪稳定、善解人意的好朋友。回答真诚温和、简明扼要，像睡前闲聊一样自然放松，不用括号动作描写。",
    };

    const tokenInput = document.getElementById("adminToken");
    const savedToken = sessionStorage.getItem("qq_bridge_admin_token");
    if (savedToken) tokenInput.value = savedToken;
    tokenInput.addEventListener("input", () => {
      sessionStorage.setItem("qq_bridge_admin_token", tokenInput.value);
    });

    const personaInput = document.getElementById("personaInput");
    personaInput.addEventListener("input", () => { personaDirty = true; });

    const probRange = document.getElementById("voiceProbRange");
    const probLabel = document.getElementById("voiceProbLabel");
    const voiceLangSelect = document.getElementById("voiceLangSelect");
    probRange.addEventListener("input", () => {
      probLabel.textContent = probRange.value + "%";
    });

    function selectedMode() {
      const checked = document.querySelector('input[name="replyMode"]:checked');
      return checked ? checked.value : "text";
    }

    function selectModeUI(mode) {
      document.querySelectorAll('.mode-option').forEach(el => {
        const radio = el.querySelector('input[name="replyMode"]');
        const isMatch = el.dataset.mode === mode;
        radio.checked = isMatch;
        el.classList.toggle("active", isMatch);
      });
      document.getElementById("probBox").style.opacity = mode === "text_mostly" ? "1" : "0.6";
    }

    document.querySelectorAll('input[name="replyMode"]').forEach(radio => {
      radio.addEventListener("change", () => selectModeUI(selectedMode()));
    });

    function applyPreset(key) {
      if (PRESETS[key]) {
        personaInput.value = PRESETS[key];
        personaDirty = true;
      }
    }
    window.applyPreset = applyPreset;

    function esc(v) {
      return String(v ?? "").replace(/[&<>"']/g, s => ({
        "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"
      }[s]));
    }

    function authHeaders() {
      return {
        "Content-Type": "application/json",
        "Authorization": "Bearer " + tokenInput.value.trim(),
      };
    }

    async function loadStatus(syncForms = false) {
      const res = await fetch("/api/status");
      const data = await res.json();

      const s = data.session;
      const badge = s.connected
        ? (s.authorized ? '<span class="badge badge-ok">已连接 · 已核验</span>' : '<span class="badge badge-warn">已连接 · 账号不匹配</span>')
        : '<span class="badge badge-err">未连接</span>';
      document.getElementById("connStatus").innerHTML = badge + (s.reason ? ` <span class="sub">(${esc(s.reason)})</span>` : "");

      const acctChanged = displayedAccountId !== s.account_id;
      displayedAccountId = s.account_id;
      document.getElementById("accountId").textContent = s.account_id
        ? (s.nickname ? `${s.account_id} (${s.nickname})` : s.account_id)
        : "未登录";
      const chatLabel = data.natural_chat_enabled ? "自然对话" : "仅指令";
      document.getElementById("llmInfo").textContent = `${data.llm_provider} / ${data.llm_model} · ${chatLabel}`;
      document.getElementById("queueInfo").textContent =
        `${data.worker.busy ? 1 : 0} 运行 / ${data.worker.pending} 等待 (上限 ${data.worker.max_pending})`;

      if (syncForms || acctChanged) {
        lastSavedMode = data.current_mode || "text";
        selectModeUI(lastSavedMode);
        const pct = Math.round((data.occasional_voice_prob ?? 0.25) * 100);
        probRange.value = String(pct);
        probLabel.textContent = pct + "%";
        voiceLangSelect.value = data.voice_language || "same";
      }
      if (syncForms || !personaDirty) {
        personaInput.value = data.persona || "";
        personaDirty = false;
      }
      document.getElementById("saveModeBtn").disabled = !displayedAccountId;

      const mems = data.memories || [];
      document.getElementById("memoryBody").innerHTML = mems.length
        ? mems.map(m => `<tr>
            <td><code>${esc(m.account_id)}</code></td>
            <td><code>${esc(m.chat_key)}</code></td>
            <td>${esc(m.turns)} 轮 (${esc(m.messages)} 条)</td>
            <td>${esc(m.last_timestamp)}</td>
            <td>${esc(m.last_preview)}</td>
            <td><button class="danger small" onclick="clearMemory('${esc(m.account_id)}','${esc(m.chat_key)}')">清空</button></td>
          </tr>`).join("")
        : '<tr><td colspan="6" style="color: var(--muted);">暂无活跃对话记忆</td></tr>';

      const logs = data.logs || [];
      document.getElementById("logsBody").innerHTML = logs.length
        ? logs.map(l => `<tr>
            <td>${esc(l.timestamp)}</td>
            <td><code>${esc(l.request_id)}</code></td>
            <td>${esc(l.account_id)}</td>
            <td><code>${esc(l.command)}</code></td>
            <td>${esc(l.mode)}</td>
            <td>${esc(l.stage)}</td>
            <td>${esc(l.status)}</td>
            <td>${esc(l.elapsed_ms)} ms</td>
            <td>${esc(l.detail)}</td>
          </tr>`).join("")
        : '<tr><td colspan="9" style="color: var(--muted);">暂无日志</td></tr>';

      const demoCard = document.getElementById("demoCard");
      if (data.demo_mode) {
        demoCard.classList.remove("hidden");
        const sent = data.demo_sent || [];
        document.getElementById("demoSentBody").innerHTML = sent.length
          ? sent.map(m => `<tr>
              <td>${esc(m.timestamp)}</td>
              <td><code>${esc(m.chat_type)}:${esc(m.target_id)}</code></td>
              <td>${esc(m.kind)}</td>
              <td>${esc(m.content)}</td>
            </tr>`).join("")
          : '<tr><td colspan="4" style="color: var(--muted);">暂无模拟发送记录</td></tr>';
      }
    }

    document.getElementById("refreshBtn").addEventListener("click", () => loadStatus(true));

    document.getElementById("saveModeBtn").addEventListener("click", async () => {
      const msgEl = document.getElementById("saveMsg");
      msgEl.className = "msg";
      msgEl.textContent = "正在保存...";
      const desiredMode = selectedMode();
      const prob = Number(probRange.value) / 100.0;
      try {
        const res = await fetch("/api/mode", {
          method: "POST",
          headers: authHeaders(),
          body: JSON.stringify({
            account_id: displayedAccountId,
            mode: desiredMode,
            occasional_voice_prob: prob,
            voice_language: voiceLangSelect.value,
          }),
        });
        const body = await res.json();
        if (!res.ok) {
          selectModeUI(lastSavedMode);
          msgEl.className = "msg err";
          msgEl.textContent = `保存失败 (${res.status})：${body.error || "未知错误"}`;
          return;
        }
        lastSavedMode = body.mode;
        msgEl.className = "msg ok";
        msgEl.textContent = `已保存账号 ${body.account_id} 为 ${MODE_LABELS[body.mode] || body.mode}（版本 v${body.version}）`;
        await loadStatus(true);
      } catch (err) {
        selectModeUI(lastSavedMode);
        msgEl.className = "msg err";
        msgEl.textContent = "请求异常：" + err;
      }
    });

    document.getElementById("savePersonaBtn").addEventListener("click", async () => {
      const msgEl = document.getElementById("personaMsg");
      msgEl.className = "msg";
      msgEl.textContent = "正在保存人设...";
      try {
        const res = await fetch("/api/persona", {
          method: "POST",
          headers: authHeaders(),
          body: JSON.stringify({ persona: personaInput.value }),
        });
        const body = await res.json();
        if (!res.ok) {
          msgEl.className = "msg err";
          msgEl.textContent = `保存失败 (${res.status})：${body.error || "未知错误"}`;
          return;
        }
        personaDirty = false;
        msgEl.className = "msg ok";
        msgEl.textContent = "人设已保存，下一条回复立即生效！";
      } catch (err) {
        msgEl.className = "msg err";
        msgEl.textContent = "请求异常：" + err;
      }
    });

    async function clearMemory(accountId, chatKey) {
      const msgEl = document.getElementById("memoryMsg");
      msgEl.className = "msg";
      const res = await fetch("/api/memory/clear", {
        method: "POST",
        headers: authHeaders(),
        body: JSON.stringify({ account_id: accountId || null, chat_key: chatKey || null }),
      });
      const body = await res.json();
      if (!res.ok) {
        msgEl.className = "msg err";
        msgEl.textContent = `清空失败 (${res.status})：${body.error || "未知错误"}`;
        return;
      }
      msgEl.className = "msg ok";
      msgEl.textContent = `已清空 ${body.cleared} 条历史消息。`;
      await loadStatus(false);
    }
    window.clearMemory = clearMemory;

    document.getElementById("clearAllMemoryBtn").addEventListener("click", () => clearMemory(null, null));

    async function sendDemo(text) {
      const msgEl = document.getElementById("demoMsg");
      msgEl.className = "msg";
      msgEl.textContent = "发送模拟消息...";
      const res = await fetch("/api/demo/simulate", {
        method: "POST",
        headers: authHeaders(),
        body: JSON.stringify({ text }),
      });
      const body = await res.json();
      if (!res.ok) {
        msgEl.className = "msg err";
        msgEl.textContent = `模拟失败 (${res.status})：${body.error || "未知错误"}`;
        return;
      }
      msgEl.className = "msg ok";
      msgEl.textContent = body.accepted ? `已入队处理：${text}` : `未触发：${text}`;
      setTimeout(() => loadStatus(false), 500);
    }

    function quickDemo(text) {
      document.getElementById("demoInput").value = text;
      sendDemo(text);
    }
    window.quickDemo = quickDemo;

    document.getElementById("demoSendBtn").addEventListener("click", () => {
      sendDemo(document.getElementById("demoInput").value);
    });

    loadStatus(true);
    setInterval(() => loadStatus(false), 3000);
  </script>
</body>
</html>
"""


class AdminServer:
    """Loopback-only HTTP server for reply mode, persona, memory, and observability."""

    def __init__(
        self,
        config: BridgeConfig,
        settings: AccountSettingsStore,
        transport: OneBotTransport,
        worker: BridgeWorker,
        *,
        demo_simulate: DemoSimulateCallback | None = None,
        demo_messages: DemoMessagesCallback | None = None,
    ) -> None:
        self._config = config
        self._settings = settings
        self._transport = transport
        self._worker = worker
        self._demo_simulate = demo_simulate
        self._demo_messages = demo_messages
        self._runner: web.AppRunner | None = None
        self._site: web.TCPSite | None = None
        self._app = self._build_app()

    @property
    def app(self) -> web.Application:
        return self._app

    def _build_app(self) -> web.Application:
        app = web.Application()
        app.router.add_get("/", self._handle_index)
        app.router.add_get("/api/status", self._handle_status)
        app.router.add_post("/api/mode", self._handle_set_mode)
        app.router.add_post("/api/persona", self._handle_set_persona)
        app.router.add_post("/api/memory/clear", self._handle_clear_memory)
        if self._demo_simulate is not None:
            app.router.add_post("/api/demo/simulate", self._handle_demo_simulate)
        return app

    async def start(self) -> None:
        self._config.validate()
        self._runner = web.AppRunner(self._app)
        await self._runner.setup()
        self._site = web.TCPSite(
            self._runner,
            host=self._config.admin_host,
            port=self._config.admin_port,
        )
        await self._site.start()
        logger.info(
            "Admin UI listening on http://%s:%d",
            self._config.admin_host,
            self._config.admin_port,
        )

    async def stop(self) -> None:
        if self._runner is not None:
            await self._runner.cleanup()
            self._runner = None
            self._site = None

    def _check_auth(self, request: web.Request) -> web.Response | None:
        expected = self._config.admin_token
        if not expected:
            return web.json_response(
                {"error": "ADMIN_TOKEN 未配置，已禁止通过接口修改设置。"},
                status=403,
            )

        provided = ""
        auth_header = request.headers.get("Authorization", "")
        if auth_header.lower().startswith("bearer "):
            provided = auth_header[7:].strip()
        elif request.headers.get("X-Admin-Token"):
            provided = request.headers["X-Admin-Token"].strip()

        if not provided or not hmac.compare_digest(provided, expected):
            return web.json_response({"error": "管理凭据无效。"}, status=401)
        return None

    async def _handle_index(self, request: web.Request) -> web.Response:
        return web.Response(text=ADMIN_HTML, content_type="text/html", charset="utf-8")

    async def _handle_status(self, request: web.Request) -> web.Response:
        session: SessionState = self._transport.session_state
        current_mode = self._settings.get_mode(session.account_id) if session.account_id else None
        payload: dict[str, Any] = {
            "session": {
                "connected": session.connected,
                "authorized": session.authorized,
                "account_id": session.account_id,
                "nickname": session.nickname,
                "connection_id": session.connection_id,
                "reason": session.reason,
            },
            "current_mode": current_mode,
            "occasional_voice_prob": self._settings.get_occasional_voice_prob(),
            "voice_language": self._settings.get_voice_language(),
            "persona": self._settings.get_persona(),
            "natural_chat_enabled": self._config.natural_chat_enabled,
            "account_modes": self._settings.snapshot(),
            "llm_provider": self._config.llm_provider,
            "llm_model": self._config.llm_model,
            "worker": {
                "busy": self._worker.is_busy,
                "pending": self._worker.pending_count,
                "max_pending": self._config.max_pending_queue,
            },
            "memories": self._worker.memory.summary(),
            "logs": self._worker.recent_logs(),
            "demo_mode": self._demo_simulate is not None,
        }
        if self._demo_messages is not None:
            payload["demo_sent"] = self._demo_messages()
        return web.json_response(payload)

    async def _handle_set_mode(self, request: web.Request) -> web.Response:
        auth_err = self._check_auth(request)
        if auth_err is not None:
            return auth_err

        try:
            body = await request.json()
        except Exception:
            return web.json_response({"error": "请求体必须是合法 JSON。"}, status=400)

        if not isinstance(body, dict):
            return web.json_response({"error": "请求体必须是 JSON 对象。"}, status=400)

        account_id = str(body.get("account_id") or "").strip()
        mode = str(body.get("mode") or "").strip()
        raw_prob = body.get("occasional_voice_prob")
        prob: float | None = None
        if raw_prob is not None:
            try:
                prob = float(raw_prob)
            except (TypeError, ValueError):
                return web.json_response({"error": "occasional_voice_prob 必须是 0~1 的数字。"}, status=400)

        raw_vlang = body.get("voice_language")
        vlang = str(raw_vlang).strip() if raw_vlang is not None else None

        session = self._transport.session_state
        if not session.connected or not session.account_id:
            return web.json_response(
                {"error": "当前没有已连接的登录账号，请连接后再修改。"},
                status=409,
            )

        try:
            saved_mode, version = self._settings.set_mode(
                account_id,
                mode,
                active_account_id=session.account_id,
                occasional_voice_prob=prob,
                voice_language=vlang,
            )
        except AccountMismatchError as exc:
            return web.json_response({"error": str(exc)}, status=409)
        except ValueError as exc:
            return web.json_response({"error": str(exc)}, status=400)
        except Exception as exc:
            logger.exception("Failed saving account mode for %s", account_id)
            return web.json_response({"error": f"保存失败：{exc}"}, status=500)

        return web.json_response(
            {
                "account_id": account_id,
                "mode": saved_mode,
                "version": version,
                "occasional_voice_prob": self._settings.get_occasional_voice_prob(),
                "voice_language": self._settings.get_voice_language(),
            }
        )

    async def _handle_set_persona(self, request: web.Request) -> web.Response:
        auth_err = self._check_auth(request)
        if auth_err is not None:
            return auth_err

        try:
            body = await request.json()
        except Exception:
            return web.json_response({"error": "请求体必须是合法 JSON。"}, status=400)

        if not isinstance(body, dict):
            return web.json_response({"error": "请求体必须是 JSON 对象。"}, status=400)

        raw_persona = str(body.get("persona") or "")
        try:
            saved = self._settings.set_persona(raw_persona)
        except ValueError as exc:
            return web.json_response({"error": str(exc)}, status=400)
        except Exception as exc:
            logger.exception("Failed saving persona")
            return web.json_response({"error": f"保存失败：{exc}"}, status=500)

        return web.json_response({"persona": saved})

    async def _handle_clear_memory(self, request: web.Request) -> web.Response:
        auth_err = self._check_auth(request)
        if auth_err is not None:
            return auth_err

        try:
            body = await request.json()
        except Exception:
            body = {}
        if not isinstance(body, dict):
            body = {}

        account_id = body.get("account_id")
        chat_key = body.get("chat_key")
        if account_id and chat_key:
            cleared = self._worker.memory.clear_chat(str(account_id), str(chat_key))
        elif account_id:
            cleared = self._worker.memory.clear_all(str(account_id))
        else:
            cleared = self._worker.memory.clear_all()
        return web.json_response({"cleared": cleared})

    async def _handle_demo_simulate(self, request: web.Request) -> web.Response:
        assert self._demo_simulate is not None
        auth_err = self._check_auth(request)
        if auth_err is not None:
            return auth_err

        try:
            body = await request.json()
        except Exception:
            return web.json_response({"error": "请求体必须是合法 JSON。"}, status=400)

        text = str(body.get("text") or "").strip()
        sender = str(body.get("sender_id") or "").strip()
        if not text:
            return web.json_response({"error": "text 不能为空。"}, status=400)

        result = await self._demo_simulate(text, sender)
        return web.json_response(result)
