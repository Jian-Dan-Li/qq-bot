# AGENTS.md — QQ Voice Bridge (`qq-bot`) 工程与运维规范

本仓库是一个基于 OneBot 11 正向 WebSocket、云端 LLM 与 GPT-SoVITS 的 QQ 语音/文字/表情包机器人，含移动端 PWA 管理台。所有改动与运维操作必须遵守以下约定。

## 1. 环境与部署拓扑
- **本地开发**：Windows PowerShell，Python 3.12 虚拟环境 `.\.venv\Scripts\python.exe`，Node.js 用于前端 JS 语法与行为测试。
- **线上托管**：可使用 Linux 用户级 systemd 服务。SSH 目标、部署路径和运行配置由操作者在本地指定，不写入仓库。
- **发布方式**：使用通用部署脚本或本地专用脚本，从干净的 `HEAD` 打包，在远端独立虚拟环境中运行全量测试及 `/healthz` 验收，失败自动回滚。
- **手机端入口**：管理台仅绑定回环地址。远程访问使用受控的 HTTPS 反向代理和 `ADMIN_ALLOWED_HOSTS` 白名单。
- **语音服务**：GPT-SoVITS 的模型、精度、语言与参考音按部署环境配置。跨主机调用可使用仅绑定回环地址的 SSH 隧道，连接信息仅保存在本地。

## 2. 安全与权限红线（最高优先级）
1. **严禁读取、打印、回显或提交 `.env` 与 `data/`**（含远端 `shared/.env`、`shared/data/`）中的任何凭据、Token、API Key、QQ 账号或聊天内容。如确需检查端口或非敏感键，仅提取目标字段名与非敏感值。
2. **未经用户明确指令，禁止执行**：`git commit`、`git push`、执行任何部署脚本（包括 `.\deploy-linux.ps1` 和本地专用脚本）、修改远端 `.env` 或重启 `qq-bot.service`。
3. **管理台安全基线**：
   - `ADMIN_HOST` 必须保持回环地址（`127.0.0.1` / `localhost` / `::1`）。
   - 所有管理写接口与敏感读接口必须经过 `_check_auth`（`ADMIN_TOKEN`）和 `_validate_host`（拒绝未授权 Host 与非法的 absolute-form 请求目标），并对 JSON/上传正文施加尺寸与读取超时上限。
   - 错误响应、日志与诊断输出必须严格脱敏，禁止暴露密钥、参考音本地路径或上游原始 traceback。
4. **前端安全与设计**：
   - 视觉与交互严格遵循根目录 `DESIGN.md`（浅色淡雾紫/冷白极简风，适配 375px 手机竖屏）。
   - 严守 CSP（`script-src 'self'`）：零内联脚本、零外部 CDN、零未转义 `innerHTML`（统一用安全 DOM API / `textContent`）。
   - 所有前端管理请求必须接入 `authGeneration` 认证代次校验与跨标签页登出中止；创建的音频 `ObjectURL` 必须在替换与登出时调用 `URL.revokeObjectURL`。
5. **人设文件禁止提交 Git**：
   - 所有人设 Markdown 文档、角色卡及自定义快捷人设预设统一单独存放在本地 `personas/` 目录（或 `PERSONAS.md` / `personas*.md` / `*.persona.md`，均已列入 `.gitignore`），**以后所有人设全部不提交 git、不推送至 GitHub**，且严禁将个人或新增人设文本硬编码写入受跟踪源码（如 `admin.html` / `admin.js`）。

## 3. 架构不变量（禁止回退）
- **持久化与向后兼容**：`settings.py`（`account_modes.json`）与 `memory.py`（`memory.json`）必须原子写回，保留损坏 JSON 保护（禁止在加载失败时覆盖原文件）；新增字段必须向后兼容旧 JSON，数值校验拒绝 `bool` 冒充数字及 `NaN`/`Inf`。
- **记忆一致性**：单条记忆删除必须强制校验 `revision`（缺失返 `400`，冲突返 `409`），并递增 `clear_generation` 防止并发回复复活已删记录；记忆查询/删除严格按当前活跃账号隔离。
- **OneBot 与并发隔离**：保持单会话 FIFO 顺序与单会话事件等待配额隔离（防止单一大水群占满全局事件配额）；OneBot 动作发送与回执共享总截止时间，并在 `finally` 无条件清理 `_pending`。
- **Worker 队列与冷却**：保持三档任务优先级（私聊/VIP > 群直接回复/总结 > 主动插话/`+1` 复读）；队列满时高优可淘汰队尾低优，低优任务拒收/淘汰不向群发忙碌提示；冷却与插话重置仅在 `_enqueue` 成功后提交。
- **分群策略、人设预设与定时日报**：`GroupPolicy` 支持热持久化与按群专属人设；定时群聊日报（`_daily_digest.py`）仅在到点窗口触发、同日不重复、不消耗 12h 手动总结冷却、不污染多轮记忆，且私聊投递目标严格校验属于 `allowed_private_qq` 白名单；`POST /api/group-digest/trigger` 保持鉴权、单飞与冷却保护。
- **TTS 合成与试听**：`/api/tts/preview` 保持鉴权、字数上限、防连点冷却与单飞保护；WAV 响应有体积上限，临时文件在 `finally` 中必清理且失败记告警日志。
- **兼容性**：严禁随意破坏现有类与方法的公共位置参数签名；新增注入依赖优先使用带默认值的 keyword-only 参数。

## 4. 改动后强制验收清单
每次代码改动交付前，必须在仓库根目录执行以下命令并确认全部通过（使用系统默认 temp，**严禁在仓库根目录残留临时测试目录**）：

```powershell
Get-ChildItem -Path src/qq_voice_bridge/templates/*.js -File | ForEach-Object {
    node --check $_.FullName
    if ($LASTEXITCODE -ne 0) { throw "JS 语法检查失败 $($_.Name)" }
}
node tests/test_admin_js.cjs
.\.venv\Scripts\python.exe -m compileall -q src tests
.\.venv\Scripts\python.exe -m pytest -q
```

新增或调整同源脚本时，须同步核对 `admin_server.py` 静态白名单、`admin.html` 加载顺序、`tests/test_admin_js.cjs` 和 `.github/workflows/ci.yml` 的覆盖范围。

## 5. 协作约定
- 默认使用简洁的简体中文沟通与汇报。
- 严格聚焦当前任务范围，不顺手重构无关模块，不引入非必要第三方依赖。
- 每次交付明确列出修改/新增文件清单、核心变更摘要与各项验证命令的真实通过结果。
