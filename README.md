# QQ Voice Bridge

基于 **OneBot 11 (LLBot 9.x)** + **云端大模型（Gemini / DeepSeek / OpenAI）** + **GPT-SoVITS V5 Turbo** 的轻量 QQ 文字/语音 AI 搭子桥接程序，支持本机 Windows 运行及 Linux 服务器 24 小时托管（可选 SSH 反向隧道按需借用本机显卡合成语音）。

## 核心特性

- **OneBot 11 正向 WebSocket**：连接 LLBot（仅本地 loopback），自动 `get_login_info` 核对登录账号、按 `echo` 匹配回执、断线自动重连。
- **4 种按账号独立持久化的回复模式**（仅监听本机 `http://127.0.0.1:8787` 管理台实时切换）：
  - `text`（仅文字）：跳过 TTS，零显存占用。
  - `text_mostly`（文字为主·偶尔语音）：每次必发文字，按可调概率或在对方自然要求「发语音/念给我听」时额外附带语音条。
  - `both`（文字 + 语音）：每次同时发送文字和语音。
  - `voice`（仅语音）：仅发语音条。
- **中文字幕 + 日语口语双语语音（可选）**：设置 `VOICE_LANGUAGE=ja` 后，单次 LLM JSON 请求同时生成 QQ 中文回复与地道日语语音台词，适配日语参考音频。
- **多供应商 LLM + 429 自动降级 + Cloudflare AI Gateway**：
  - 支持 `gemini`、`deepseek`（兼容任意 OpenAI `/chat/completions` 中转站）与 `openai`。
  - 支持配置 `LLM_FALLBACK_MODEL` 在触发 HTTP 429 限流时自动切备用模型重试。
  - 支持 `GEMINI_BASE_URL` 与 `CF_AIG_TOKEN` 接入 Cloudflare AI Gateway（Authenticated Gateway）。
- **面向百人群优化的群聊策略**：
  - 支持 `@机器人`、引用回复机器人消息、可选关键词唤醒及低频路过插话（带最近 8 条群上下文）。
  - **VIP 独立 CD 池（默认 3s）+ 队列预留**，与**普通群友共享 CD 池（默认 25s）**完全隔离。
  - **人多自动 `@对方`、安静单聊不加 `@`**，避免多人连问时分不清在回谁。
  - 群聊发言人标识脱敏为中性编号（`[群友#尾号]`），防止模型误读群昵称或遭遇群名片提示词注入。
- **定制人设 + 分会话多轮记忆**：管理台可在线修改人设、概率、语音语种并一键清空记忆。
- **安全边界**：管理台强制仅绑定 `127.0.0.1` 并要求 `ADMIN_TOKEN` 鉴权；`.env` 与运行时 `data/` 已在 `.gitignore` 中排除。

## 1. 本地快速开始

复制配置模板并填写自己的参数（`.env` 不会被提交到 Git）：

```powershell
Copy-Item .env.example .env
```

必填项参考：
- `ONEBOT_WS_URL`、`ONEBOT_TOKEN`、`ALLOWED_PRIVATE_QQ`、`ALLOWED_GROUP_IDS`
- `LLM_PROVIDER`（`gemini` / `deepseek` / `openai`）、`LLM_MODEL`、对应 API Key（如走 Cloudflare AI Gateway 可填 `GEMINI_BASE_URL` 与 `CF_AIG_TOKEN`）
- `TTS_URL`、`TTS_REF_AUDIO`、`TTS_REF_TEXT`（语音模式需要）
- `ADMIN_TOKEN`（管理台本地鉴权凭据）

安装依赖并启动：

```powershell
python -m venv .venv
.\.venv\Scripts\pip.exe install -r requirements.txt

# 本地模拟模式（无需先连 LLBot）
.\.venv\Scripts\python.exe run.py --demo

# 正常模式（连接 LLBot）
.\.venv\Scripts\python.exe run.py
```

Windows 也可直接使用根目录启动脚本：
- `start-text-only.bat`：纯文字轻量启动并打开管理页。
- `start-all.bat`：启动本地 GPT-SoVITS V5 Turbo API（通过环境变量或 `.env` 中的 `GPT_SOVITS_DIR` 指定路径）与桥接程序。

## 2. Linux 服务器 24 小时部署（systemd + SSH 隧道）

1. 在服务器部署 LLBot（`LuckyLillia-linux-x64 --direct`）和 `qq-bot`（均仅监听 `127.0.0.1`，不开放公网端口），持久化 `.env` 和 `data/` 至 `~/deployments/qq-bot/shared/`。
2. 从 Windows 一键打包、校验 SHA-256、远端跑 `pytest` 并原子切换软链发布：
   ```powershell
   .\deploy-linux.ps1 -Target <your-ssh-alias>
   ```
3. 通过 SSH 隧道在本机安全访问远端管理台（`8787`）与 LLBot WebUI（`3080`）：
   - 纯管理：`open-remote-console.bat <your-ssh-alias>`
   - 管理 + 反向映射本机显卡 TTS（`-R 127.0.0.1:9880:127.0.0.1:9880`）：`open-remote-with-local-tts.bat <your-ssh-alias>`

## 3. 运行自动化测试

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```
