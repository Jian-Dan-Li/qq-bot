# QQ Voice Bridge

QQ Voice Bridge 通过 OneBot 11 正向 WebSocket 接入 LLBot，调用 Gemini、OpenAI 或 DeepSeek 生成聊天回复，并可通过 GPT-SoVITS 合成 QQ 语音。支持 Windows 本机运行和 Linux 托管。

## 功能

- **私聊与群聊**。按私聊账号和群号设白名单。白名单私聊可直接对话，群聊支持 @机器人、回复机器人及关键词唤醒，也可开启低频主动插话。群聊 VIP（私聊白名单与 `GROUP_VIP_QQ` 的并集）与普通群成员分别使用默认 3 秒和 25 秒的回复冷却。群内多人交谈时，机器人可在回复中 @提问者。
- **群聊总结与 +1 复读**。用 `/总结`、`/summary`、`/总结 200`、`/总结 2h` 或 @机器人说“总结一下”。默认取最近 100 条，每群缓存 300 条，缓存不足时可通过 OneBot 补拉历史。普通群成员默认共享每群 12 小时总结冷却，VIP 可跳过。总结走 LLM，输出纯文本，独立于多轮记忆。连续至少 3 位不同成员发送同样的纯文本时，可在该轮跟发一次，每群默认冷却 60 秒。复读直接发送文本，无需模型调用。
- **语音与记忆**。按登录账号保存 `text`（默认，仅文字）、`text_mostly`（文字为主、偶尔附带语音）、`both`（文字和语音）或 `voice`（语音）模式。`/say` 可显式请求语音并指定情绪，群内仅 VIP 可用。设置 `VOICE_LANGUAGE=ja` 可生成中文文字回复和日语语音。多轮记忆按会话保存，可在管理台清理。
- **表情包与拍一拍**。表情包按 `tsundere`、`happy`、`laugh`、`angry`、`question`、`comfort`、`sleepy` 分类。管理台支持上传、预览、删除和调整发送概率。启用后，有可用图片的纯文字聊天回复可附带表情包。拍一拍独立使用本地台词和反拍概率。
- **云端模型与识图**。可设置同一供应商的备用模型，在主模型限流、上游服务错误或请求超时时重试。Gemini 支持在私聊发图、群聊 @机器人带图和相关引用消息中按需识图，默认最多 2 张、单张 3 MiB。下载校验公开网络地址及重定向目标，并限制下载体积。

## 目录与处理流程

`run.py` 加载配置，`app.py` 装配连接、管理台和任务队列。OneBot 事件经消息处理器检查会话与白名单后进入队列，由 worker 准备内容、核对会话状态，再发回文本、语音或表情包。

```text
.
├── .github/workflows/ci.yml
├── .env.example
├── requirements.txt
├── pytest.ini
├── run.py
├── voice_refs.example.json
├── src/qq_voice_bridge/
│   ├── app.py               # 应用装配、运行和模拟模式
│   ├── config.py            # 环境变量、默认值和校验
│   ├── onebot_client.py     # 登录核对、回执匹配和断线重连
│   ├── handlers.py          # 消息入口、授权与命令分发
│   ├── _message_content.py  # 消息段及引用内容解析
│   ├── _group_message.py    # 群消息触发、冷却、总结和 +1 复读
│   ├── _poke_notice.py       # 拍一拍事件
│   ├── worker.py            # 队列、会话检查和回复投递
│   ├── _worker_reply.py     # 对话、识图和语音回复内容准备
│   ├── _worker_commands.py  # 清理记忆、拍一拍、总结和复读任务
│   ├── llm_client.py        # 云端模型请求与备用模型切换
│   ├── _llm_prompts.py      # 提示词构造、模型输出解析和错误脱敏
│   ├── _vision_media.py     # 图片地址校验与限量下载
│   ├── tts_client.py        # GPT-SoVITS 合成与参考音
│   ├── stickers.py          # 分类图库、上传校验和选图
│   ├── memory.py            # 分会话多轮记忆
│   ├── settings.py          # 账号模式与管理台设置持久化
│   ├── models.py            # 会话和队列任务模型
│   ├── admin_server.py      # 本地管理 API、鉴权与响应头
│   └── templates/
│       ├── admin.html
│       ├── admin.css
│       └── admin.js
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
| `ADMIN_HOST`、`ADMIN_PORT`、`ADMIN_TOKEN` | 管理台的回环监听地址、端口和自定义随机凭据。 |
| `ADMIN_ALLOWED_HOSTS` | 额外允许的 HTTP Host，默认留空。多个精确主机名或 IP 地址用逗号分隔，省略协议、端口和路径。 |
| `GROUP_SUMMARY_*`、`GROUP_REPEAT_*`、`STICKER_*` | 群聊总结、+1 复读和表情包各有启用开关及独立限制，默认值见模板。 |

```powershell
# 正常模式，连接 LLBot
.\.venv\Scripts\python.exe run.py

# 本地模拟私聊，使用终端打印的临时管理凭据
.\.venv\Scripts\python.exe run.py --demo
```

模拟模式使用独立的临时本地状态，无需连接 LLBot。测试普通模型回复仍需配置对应供应商，也可以用 `/ping` 验证消息流程。Windows 可用 `start-text-only.bat` 启动桥接，或用 `start-all.bat` 同时启动 GPT-SoVITS。后者可通过环境变量或本地配置中的 `GPT_SOVITS_DIR` 定位安装目录。

### 管理台

默认在本机回环地址 `http://127.0.0.1:8787` 打开。服务限制在 `127.0.0.1`、`localhost` 或 `::1` 监听并校验请求的 `Host`。网页与静态资源可直接加载，`/healthz` 提供进程健康状态和发布标识。

在页面中输入 `ADMIN_TOKEN` 才能查看运行状态、编辑设置、管理记忆或访问表情包。页面将凭据保存在当前标签页的 `sessionStorage`，通过 `Authorization: Bearer <管理凭据>` 发送。API 也接受 `X-Admin-Token` 请求头。凭据未配置时管理 API 返回 403，凭据缺失或不匹配时返回 401。API 响应设置 `Cache-Control: no-store`。管理页的 CSP 将脚本和样式限制为同源资源，并禁止页面被嵌入。

#### 手机通过 Tailscale Serve 接入

1. 将桥接主机和手机接入同一 tailnet，启用 MagicDNS 与 HTTPS，并确认手机有访问主机 HTTPS 端口的权限。
2. 管理台使用 `ADMIN_HOST=127.0.0.1` 并配置随机 `ADMIN_TOKEN`。在主机执行 `tailscale serve --bg http://127.0.0.1:8787`。如已调整 `ADMIN_PORT`，将命令中的端口改为实际值。
3. 从 `tailscale serve status` 显示的 HTTPS 地址复制完整主机名，例如 `bot.example-tailnet.ts.net`。设置 `ADMIN_ALLOWED_HOSTS=bot.example-tailnet.ts.net` 后重启桥接。
4. 在手机浏览器打开该 HTTPS 地址，在管理页输入凭据。iOS Safari 可从分享菜单选择“添加到主屏幕”，Android 可从浏览器菜单选择“添加到主屏幕”或“安装应用”。

Serve 通过 tailnet 转发请求。管理页、图标及静态应用清单 `/manifest.json` 允许匿名读取，管理 API 继续校验凭据。更多命令见 [Tailscale Serve 官方文档](https://tailscale.com/docs/reference/tailscale-cli/serve)。

## Linux 托管

仓库的 `deploy-linux.ps1` 用于从 Windows 发布到已配置的 Linux 主机。远端由用户级 systemd 服务运行，配置与运行数据放在共享目录。发布脚本默认从干净工作区的 `HEAD` 打包，也支持用 `-Ref` 选择提交或标签。候选版本独立安装依赖并通过测试后才切换发布链接，再进行健康检查，失败时自动回滚。远程管理可使用 `open-remote-console.bat` 建立 SSH 隧道，或用 `open-remote-with-local-tts.bat` 同时反向转发本机 TTS。通过隧道使用本机 TTS 时，参考音仍采用 TTS 宿主机上的路径。

## 开发与测试

在仓库根目录使用已激活的 Python 3.12 虚拟环境执行以下命令。依赖清单已包含 pytest 和 pytest-asyncio。

```sh
python -m pip install -r requirements.txt
python -m compileall -q src tests
python -m pytest -q
```

GitHub Actions 在向 `main` 推送及提交拉取请求时运行 CI，使用 `ubuntu-latest` 和 Python 3.12，依次安装依赖、编译源码和测试文件，再运行 `pytest -q`。
