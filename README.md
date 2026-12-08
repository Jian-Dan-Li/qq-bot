# QQ Voice Bridge

基于 **OneBot 11 (LLBot 9.x)** + **云端大模型（Gemini / DeepSeek / OpenAI）** + **GPT-SoVITS V5 Turbo** 的轻量 QQ 文字/语音 AI 搭子桥接程序，支持本机 Windows 运行及 Linux 服务器 24 小时托管（可选 SSH 反向隧道按需借用本机显卡合成语音）。

## 核心特性

- **OneBot 11 正向 WebSocket**：连接 LLBot（仅本地 loopback），自动 `get_login_info` 核对登录账号、按 `echo` 匹配回执、断线自动重连。
- **4 种按账号独立持久化的回复模式**（仅监听本机 `http://127.0.0.1:8787` 管理台实时切换）：
  - `text`（仅文字）：跳过 TTS，零显存占用。
  - `text_mostly`（文字为主·偶尔语音）：每次必发文字，按可调概率或在对方自然要求「发语音/念给我听」时额外附带语音条。
  - `both`（文字 + 语音）：每次同时发送文字和语音。
  - `voice`（仅语音）：仅发语音条。
- **中文字幕 + 日语口语双语语音 & 多情绪参考音动态切换**：
  - 设置 `VOICE_LANGUAGE=ja` 后，单次 LLM JSON 请求同时生成 QQ 中文回复、地道日语语音台词与语气标签（`normal` / `intense` / `stern` / `surprised` 等）。
  - 支持热加载多情绪参考音配置（参考 `voice_refs.example.json` 复制到 `data/voice_refs.json`），要求每条参考音频在 3～10 秒内。
    `ref_audio` 和 `TTS_REF_AUDIO` 由实际运行 GPT-SoVITS 的主机解析。Windows 宿主使用 Windows 路径，例如 `D:/qq-voice/voices/ref_normal.wav`。Linux 宿主将其改为 Linux 路径，例如 `/home/user/gpt-sovits/refs/ref_normal.wav`。通过 SSH 反向隧道连接 Windows 上的 GPT-SoVITS 时，仍使用 Windows 路径。
  - `/say` 指令（群内仅 VIP 可用）强制附带语音，支持 `#强烈` / `#威严` / `#惊讶` / `#平静` 手动指定语气与自动语义推断，并采用低温（`0.2`）严格保标点翻译（原句已是日语假名时直通合成）。
- **多供应商 LLM + 429/503/超时自动降级 + Cloudflare AI Gateway**：
  - 支持 `gemini`、`deepseek`（兼容任意 OpenAI `/chat/completions` 中转站）与 `openai`。
  - 支持配置 `LLM_FALLBACK_MODEL`，主模型触发 HTTP `429`、`5xx`（含 `503`）或超时时自动切备用模型重试。
  - 支持 `GEMINI_BASE_URL` 与 `CF_AIG_TOKEN` 接入 Cloudflare AI Gateway（Authenticated Gateway）。
- **按需多模态识图（Gemini `inlineData`）**：
  - 支持私聊发图、群聊 `@机器人` 带图，以及引用纯图片消息触发识图（流式下载校验单张 ≤ 3MB、最多 2 张，路过插话不下载图片）。
- **分类表情包图库 & 拍一拍互动**：
  - 支持 7 类情绪表情包（`tsundere` / `happy` / `laugh` / `angry` / `question` / `comfort` / `sleepy`），可在管理台网页端直接上传、预览、删除和调概率，与语音互斥，VIP 与普通群友独立冷却。
  - 响应 `notice.notify.poke` 拍一拍事件，内置本地傲娇台词池与连拍防刷警告，按概率反手拍回（0 LLM / 0 TTS 消耗）。
- **清爽纯客观群聊省流总结**：
  - 群内支持 `/总结`（默认 100 条）、`/总结 200`、`/总结 2h` / `/总结 30分钟` 及 `@机器人 省流 / 总结一下`。
  - 群内全员可用：普通群友群共享 12 小时冷却（`GROUP_SUMMARY_COOLDOWN_SEC=43200`），VIP 无冷却。
  - 本地 300 条环形缓存 + LLBot `get_group_msg_history` 冷启动补拉，输出纯文本客观纪要（不走语音、不发表情包、不写入多轮聊天记忆）。
- **面向百人群优化的群聊策略**：
  - 支持 `@机器人`、二级引用回复读取（本地索引 + `get_msg` 兜底，含仅引用 + `@机器人`）、保留句中刻意 `@他人` 称呼、可选关键词唤醒及低频路过插话。
  - **VIP 独立 CD 池（默认 3s）+ 队列预留**，与**普通群友共享 CD 池（默认 15s）**完全隔离。
  - **人多自动 `@对方`、安静单聊不加 `@`**，避免多人连问时分不清在回谁。
  - 群聊发言人标识脱敏为中性编号（`[群友#尾号]`），防止模型误读群昵称或遭遇群名片提示词注入。
- **定制人设 + 分会话多轮记忆**：管理台可在线修改人设、概率、语音语种、表情包开关并一键清空记忆。
- **安全边界**：管理台强制仅绑定 `127.0.0.1` 并要求 `ADMIN_TOKEN` 鉴权；`.env` 与运行时 `data/` 已在 `.gitignore` 中排除。

## 1. 本地快速开始

复制配置模板并填写自己的参数（`.env` 不会被提交到 Git）：

```powershell
Copy-Item .env.example .env
```

必填项参考：
- `ONEBOT_WS_URL`、`ONEBOT_TOKEN`、`ALLOWED_PRIVATE_QQ`、`ALLOWED_GROUP_IDS`
- `LLM_PROVIDER`（`gemini` / `deepseek` / `openai`）、`LLM_MODEL`、对应 API Key（如走 Cloudflare AI Gateway 可填 `GEMINI_BASE_URL` 与 `CF_AIG_TOKEN`）
- `TTS_URL`、`TTS_REF_AUDIO`、`TTS_REF_TEXT`（语音模式需要；如需多情绪切换，可复制 `voice_refs.example.json` 为 `data/voice_refs.json`）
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
   默认要求工作区干净，并从 `HEAD` 提交打包。用 `-Ref <commit-or-tag>` 指定其他 Git 提交，发布目录中的 `.commit_sha` 记录实际提交。传入 `-AllowDirty` 会改为打包当前工作区，并在 `.commit_sha` 中记录 `dirty`。两种包均包含 `voice_refs.example.json`。

   部署成功后保留最近 5 个发布目录，并额外保护当前版本和上一版回滚目录。上传目录中超过 7 天的 `.tar` 与 `deploy-*.sh` 文件会被清理。
3. 通过 SSH 隧道在本机安全访问远端管理台（`8787`）与 LLBot WebUI（`3080`）：
   - 纯管理：`open-remote-console.bat <your-ssh-alias>`
   - 管理 + 反向映射本机显卡 TTS（`-R 127.0.0.1:9880:127.0.0.1:9880`）：`open-remote-with-local-tts.bat <your-ssh-alias>`

## 3. 运行自动化测试

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```
