# QQ Voice Bridge

QQ Voice Bridge 通过 OneBot 11 正向 WebSocket 接入 LLBot，调用 Gemini、OpenAI 或 DeepSeek 生成聊天回复，并可通过 GPT-SoVITS 合成 QQ 语音。支持 Windows 本机运行和 Linux 托管。

## 功能

- **私聊与群聊**。按私聊账号和群号设白名单。白名单私聊可直接对话，群聊支持 `@` 机器人、引用回复及关键词唤醒，也可开启低频主动插话。群聊 VIP（私聊白名单与 `GROUP_VIP_QQ` 的并集）与普通群成员分别使用默认 3 秒和 25 秒的回复冷却。群内多人交谈时，机器人可在回复中 `@` 提问者。
- **分群热策略与大群抗压**。可在管理台按群号独立配置静音、关键词唤醒、主动插话（开关/冷却/概率/消息门槛）、普通与 VIP 冷却、`+1` 复读、拍一拍与群总结开关，支持即时热生效与「大群省流 / 低打扰」「临时静音」「恢复跟随全局」一键预设。OneBot 层对单会话事件等待做配额隔离，Worker 采用三档优先级队列（私聊/VIP > 群直接回复/总结 > 主动插话/`+1` 复读），队列满时高优可淘汰队尾低优且低优不向群刷忙碌提示，避免高流量大群挤占私聊与小群体验。
- **群聊总结、定时日报与 `+1` 复读**。手动可用 `/总结`、`/summary`、`/总结 200`、`/总结 2h` 或 `@` 机器人说“总结一下”（默认取最近 100 条，每群缓存 300 条，不足时通过 OneBot 补拉历史；普通群成员共享 12 小时冷却，VIP 跳过）。支持按群配置**定时群聊日报（Daily Digest）**：每天在设定的 `HH:MM` 自动汇总近 24 小时群聊精华，可选发到本群或仅私聊推送给指定白名单管理员（即使该群平时静音也可静默私聊推送），支持最小消息门槛防发空报与管理台一键「立即试发一次」。连续至少 3 位不同成员发送同样纯文本时自动 `+1` 复读，不调用模型。
- **语音合成与在线调参试听**。按登录账号保存 `text`（默认，仅文字）、`text_mostly`（文字为主、偶尔附带语音）、`both`（文字和语音）或 `voice`（语音）模式。`/say` 可显式请求语音并指定情绪（群内限 VIP）。设置 `VOICE_LANGUAGE=ja` 可生成中文文字回复与日语语音（兼容 GPT-SoVITS `v2ProPlus` / `v5`）。支持多参考音音色融合（`aux_ref_audio_paths`）以及 `top_k`、`top_p`、`temperature`、`repetition_penalty`、`speed_factor`、`cfg_rate`、`fragment_interval` 等推理参数热调，并可在管理台选情绪输入台词在线 `<audio>` 试听（播完自动清理临时 WAV）。
- **多轮记忆与多套人设预设**。多轮记忆按登录账号与会话隔离保存，可在管理台展开查看各会话对话明细，支持清空单会话/全部记忆或精确删除单条跑偏记忆（强制 `revision` 版本校验防索引漂移误删，并递增 `clear_generation` 防并发回复复活）。支持保存多套命名人设预设一键应用到全局，也支持在分群策略中为不同群分别绑定专属人设。
- **表情包与拍一拍**。表情包按 `tsundere`、`happy`、`laugh`、`angry`、`question`、`comfort`、`sleepy` 分类。管理台支持上传、预览、删除和调整发送概率。启用后，有可用图片的纯文字聊天回复可附带表情包。拍一拍独立使用本地台词和反拍概率。
- **云端模型与按需识图**。支持 Gemini、OpenAI 或 DeepSeek，并可设置同供应商备用模型在限流、上游报错或超时时自动重试。Gemini 支持在私聊发图、群聊 `@` 机器人带图及引用消息中按需识图（默认最多 2 张、单张 3 MiB），下载校验公开网络地址及重定向目标并限制体积。
- **运行健康统计、运维中心与一键自检**。提供 8 服务运行健康状态、24h/7d/30d 趋势、P50/P95 延迟与脱敏请求追踪、异常聚合与自动归档、可选本地参考成本估算（默认关闭、零联网、非真实账单）、基于 SQLite Online Backup API 的私有托管备份与独立临时目录恢复演练、配置变更历史对比与乐观锁回滚、可选 UTF-8 滚动脱敏文件日志（`LOG_FILE`）以及零外部请求的发布前只读配置自检。
- **智能模型路由、分层长期记忆、拟人化对话与主动定时调度**。支持按复杂度路由与付费模型显式白名单、SQLite 原子全局额度账本与 Prompt Caching 统计、SQLite FTS5 分层长期事实记忆与多账号/群隔离、10 类对话意图与有界自然衰减情绪状态、以及默认关闭的统一主动交互引擎与多实例防重持久化定时任务。
- **运维文档与变更日志**。发布、升级、自检、备份与三类回滚步骤见 [docs/RELEASE_AND_OPERATIONS.md](docs/RELEASE_AND_OPERATIONS.md)，版本演进见 [CHANGELOG.md](CHANGELOG.md)。

## 目录与处理流程

`run.py` 加载配置，`app.py` 装配连接、管理台、定时日报调度器与任务队列。OneBot 事件经消息处理器按会话顺序与白名单过滤后进入优先级队列，由 worker 准备内容、核对会话状态，再发回文本、语音或表情包。

```text
.
├── .github/workflows/ci.yml
├── .env.example
├── AGENTS.md
├── DESIGN.md
├── requirements.txt
├── pytest.ini
├── run.py
├── voice_refs.example.json
├── src/qq_voice_bridge/
│   ├── app.py               # 应用装配、生命周期、定时任务与模拟模式
│   ├── config.py            # 环境变量、默认值与校验
│   ├── onebot_client.py     # 登录核对、回执匹配、配额隔离与断线重连
│   ├── handlers.py          # 消息入口、授权与命令分发
│   ├── _message_content.py  # 消息段及引用内容解析
│   ├── _group_message.py    # 群消息触发、冷却、总结和 +1 复读
│   ├── _group_policy.py     # 分群热策略与定时日报字段模型及校验
│   ├── _daily_digest.py     # 按群定时群聊日报调度与推送
│   ├── _poke_notice.py      # 拍一拍事件
│   ├── worker.py            # 优先级队列、会话核对与任务调度
│   ├── _worker_reply.py     # 对话、识图、按群人设与语音回复准备
│   ├── _worker_commands.py  # 清理记忆、拍一拍、总结和复读任务
│   ├── _worker_delivery.py  # 文本、语音、表情包投递与忙碌提示
│   ├── llm_client.py        # 云端模型请求与备用模型切换
│   ├── _llm_prompts.py      # 提示词构造、模型输出解析和错误脱敏
│   ├── _vision_media.py     # 图片地址校验与限量下载
│   ├── tts_client.py        # GPT-SoVITS 合成、多参考音融合与热调参
│   ├── stickers.py          # 分类图库、上传校验和选图
│   ├── memory.py            # 分会话多轮记忆、明细与 revision 防误删
│   ├── settings.py          # 账号模式、人设预设、分群策略与 TTS 调参持久化
│   ├── _health_stats.py     # 24h 有界运行健康统计与脱敏错误摘要
│   ├── _diagnostics.py      # 一键自检诊断探针
│   ├── models.py            # 会话和队列任务模型
│   ├── admin_server.py      # 本地管理 API、鉴权、Host 校验与路由装配
│   ├── _admin_settings.py   # 模式、人设预设、分群策略、日报触发与 TTS 试听路由
│   ├── _admin_stickers.py   # 表情包上传、预览与删除路由
│   └── templates/
│       ├── admin.html
│       ├── admin.css
│       ├── admin.js         # 管理台核心认证、代次保护与状态拉取
│       ├── admin-nav.js     # 顶部快捷导航滑动跟随（Scroll-Spy）
│       ├── admin-status.js  # 状态卡、24h 健康统计与一键自检
│       ├── admin-editors.js # 模式、TTS 试听调参与人设预设编辑
│       ├── admin-groups.js  # 分群热策略与定时日报配置
│       ├── admin-stickers.js# 表情包图库预览与上传管理
│       └── admin-memory.js  # 多轮记忆明细浏览与单条删除
└── tests/
```

## 本地运行

使用 Python 3.12 可与 CI 保持一致。在仓库根目录执行以下 Windows PowerShell 命令。

```powershell
Copy-Item .env.example .env
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

按 [配置模板](.env.example) 填写所需项目。真实凭据、地址和账号仅填入自己的运行配置。`.env` 和运行时 `data/` 已被 Git 忽略。已有同名环境变量优先，也可用 `run.py --env <配置路径>` 指定配置文件。

| 配置 | 用途 |
| --- | --- |
| `ONEBOT_WS_URL`、`ONEBOT_TOKEN`、`EXPECTED_SELF_QQ` | 对接 LLBot 的正向 WebSocket。令牌与 LLBot 保持一致，可选填预期登录账号，账号不匹配时暂停自动回复。 |
| `ALLOWED_PRIVATE_QQ`、`ALLOWED_GROUP_IDS`、`GROUP_VIP_QQ` | 用英文逗号分隔。空的私聊或群白名单会关闭对应入口。 |
| `LLM_PROVIDER`、`LLM_MODEL`、对应的 `*_API_KEY` | 选择供应商并填写凭据。模型留空时分别使用 `gemini-2.5-flash`、`gpt-4o-mini` 或 `deepseek-chat`。可通过 `GEMINI_BASE_URL` 与 `CF_AIG_TOKEN` 接入启用鉴权的 Cloudflare AI Gateway。 |
| `TTS_URL`、`TTS_REF_AUDIO`、`TTS_REF_TEXT` | 使用语音时配置合成接口与参考音。参考音路径由实际运行 GPT-SoVITS 的主机解析。多情绪参考音可按 [voice_refs.example.json](voice_refs.example.json) 配置到 `TTS_EMOTION_REFS_FILE`，支持热加载。 |
| `TTS_AUX_REF_AUDIOS`、`TTS_TOP_K`、`TTS_TOP_P`、`TTS_TEMPERATURE`、`TTS_REPETITION_PENALTY`、`TTS_SPEED_FACTOR`、`TTS_CFG_RATE`、`TTS_FRAGMENT_INTERVAL` | 可选的 GPT-SoVITS 高级推理参数（多参考音逗号分隔，自动剔除当前主参考音防重复）；留空采用服务端默认，也可在管理台实时热覆盖。 |
| `ADMIN_HOST`、`ADMIN_PORT`、`ADMIN_TOKEN` | 管理台的回环监听地址、端口和自定义随机凭据。 |
| `ADMIN_ALLOWED_HOSTS` | 额外允许的 HTTP Host，默认留空。多个精确主机名或 IP 地址用逗号分隔，省略协议、端口和路径。 |
| `GROUP_SUMMARY_*`、`GROUP_REPEAT_*`、`STICKER_*` | 群聊总结、+1 复读和表情包各有启用开关及独立限制，默认值见模板。 |
| `LOG_FILE`、`LOG_MAX_BYTES`、`LOG_BACKUP_COUNT` | 可选滚动文件日志（默认留空仅输出标准流，兼容 `systemd`/`journald` 与 Windows；默认 10 MiB × 5 份，默认对凭据脱敏）。 |
| `LLM_BUDGET_*`、`LLM_SMART_ROUTING_ENABLED`、`LLM_PAID_MODELS_ALLOWED` | 全局额度账本路径与保留天数（默认 90 天）、智能路由开关（默认关闭）与付费模型显式白名单（默认留空拒绝）。 |

```powershell
# 正常模式，连接 LLBot
.\.venv\Scripts\python.exe run.py

# 本地模拟私聊，使用终端打印的临时管理凭据
.\.venv\Scripts\python.exe run.py --demo
```

模拟模式使用独立的临时本地状态，无需连接 LLBot。测试普通模型回复仍需配置对应供应商，也可以用 `/ping` 验证消息流程。Windows 可用 `start-text-only.bat` 启动桥接，或用 `start-all.bat` 同时启动 GPT-SoVITS。后者可通过环境变量或本地配置中的 `GPT_SOVITS_DIR` 定位安装目录。

### 管理台

默认在本机回环地址 `http://127.0.0.1:8787` 打开。服务限制在 `127.0.0.1`、`localhost` 或 `::1` 监听并校验请求的 `Host`。网页与静态资源可直接加载，`/healthz` 提供进程健康状态和发布标识。

在页面中输入 `ADMIN_TOKEN` 才能查看运行状态、运行一键自检、试听与调整 TTS、编辑人设/分群策略/定时日报、查看和删改记忆或访问表情包。页面默认将凭据保存在当前标签页的 `sessionStorage`，也可勾选「记住此设备」存入 `localStorage` 并支持一键登出与**跨标签页登出同步**，请求通过 `Authorization: Bearer <管理凭据>` 发送并受认证代次保护。API 也接受 `X-Admin-Token` 请求头。凭据未配置时管理 API 返回 403，凭据缺失或不匹配时返回 401。API 响应设置 `Cache-Control: no-store`。管理页采用响应式移动端布局（顶部快捷导航支持手动滑动跟随 Scroll-Spy），CSP 将脚本和样式限制为同源资源并禁止页面被嵌入。

#### 手机通过 Tailscale Serve 接入

1. 将桥接主机和手机接入同一 tailnet，启用 MagicDNS 与 HTTPS，并确认手机有访问主机 HTTPS 端口的权限。
2. 管理台使用 `ADMIN_HOST=127.0.0.1` 并配置随机 `ADMIN_TOKEN`。在主机执行 `tailscale serve --bg http://127.0.0.1:8787`。如已调整 `ADMIN_PORT`，将命令中的端口改为实际值。
3. 从 `tailscale serve status` 显示的 HTTPS 地址复制完整主机名，例如 `bot.example-tailnet.ts.net`。设置 `ADMIN_ALLOWED_HOSTS=bot.example-tailnet.ts.net` 后重启桥接。
4. 在手机浏览器打开该 HTTPS 地址，在管理页输入凭据。iOS Safari 可从分享菜单选择“添加到主屏幕”，Android 可从浏览器菜单选择“添加到主屏幕”或“安装应用”。

Serve 通过 tailnet 转发请求。管理页、图标及静态应用清单 `/manifest.json` 允许匿名读取，管理 API 继续校验凭据。更多命令见 [Tailscale Serve 官方文档](https://tailscale.com/docs/reference/tailscale-cli/serve)。

## Linux 托管

仓库的 `deploy-linux.ps1` 用于从 Windows 发布到已配置的 Linux 主机。远端由用户级 systemd 服务运行，配置与运行数据放在共享目录。发布脚本默认从干净工作区的 `HEAD` 打包，也支持用 `-Ref` 选择提交或标签。候选版本独立安装依赖并通过测试后才切换发布链接，再进行健康检查，失败时自动回滚。远程管理可使用 `open-remote-console.bat` 建立 SSH 隧道，或用 `open-remote-with-local-tts.bat` 同时反向转发本机 TTS。通过隧道使用本机 TTS 时，参考音仍采用 TTS 宿主机上的路径。

## 开发与测试

在仓库根目录使用已激活的 Python 3.12 虚拟环境与 Node.js 22 执行以下命令。依赖清单已包含 `pytest` 和 `pytest-asyncio`。

```sh
for script in src/qq_voice_bridge/templates/*.js; do node --check "$script"; done
node tests/test_admin_js.cjs
python -m pip install -r requirements.txt
python -m compileall -q src tests
python -m pytest -q
```

GitHub Actions 在向 `main` 推送及提交拉取请求时运行 CI，使用 `ubuntu-latest`、Python 3.12 与 Node.js 22，依次校验全部管理台前端 JS 语法与行为测试、安装 Python 依赖、编译源码与测试文件，再运行全量 `pytest -q`（当前 1,800+ 项自动化测试）。
