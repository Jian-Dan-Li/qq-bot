# QQ Voice Bridge 部署、升级、自检、备份与回滚手册（v0.2.0-rc.1）

本文档面向本地 Windows 运行与 Linux systemd 托管场景，明确区分**代码回滚**、**配置回滚**与**数据库恢复**，并提供正式上线前检查清单。

---

## 1. 环境与全新安装

1. **基础环境**：Python 3.12、Node.js 22（开发/验收）、虚拟环境 `.venv`。
2. **依赖安装**：
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
   ```
   - **Windows 时区说明**：`requirements.txt` 已声明 `tzdata>=2024.1; sys_platform == "win32"`。若仅使用 `Asia/Shanghai`、`UTC` 或固定偏移（如 `+08:00`），代码内置兼容；若需使用 `America/New_York`、`Europe/London` 等 IANA 时区，**必须在目标 Windows 虚拟环境中安装 `tzdata`**，否则调度器与配置自检会明确报错拒绝，避免静默使用错误时间。
3. **初始化配置**：
   ```powershell
   Copy-Item .env.example .env
   ```
   按需填写 OneBot、白名单、LLM 与随机 `ADMIN_TOKEN`。严禁提交 `.env`、`data/` 与 `personas/` 至 Git。
4. **默认安全状态**：
   - 主动交互（`proactive_policy.enabled`）：**默认关闭**。
   - 智能模型路由（`LLM_SMART_ROUTING_ENABLED`）：**默认关闭**。
   - 付费模型白名单（`LLM_PAID_MODELS_ALLOWED`）：**默认为空（拒绝未授权付费模型）**。
   - 本地参考成本估算（`cost_estimation.enabled`）：**默认关闭、零联网**。
   - 日志文件轮转（`LOG_FILE`）：默认留空（仅输出标准流，兼容 `systemd`/`journald`）；设置 `LOG_FILE` 后自动启用 UTF-8 轮转（默认 `10 MiB × 5 份`）并默认对凭据脱敏。

---

## 2. 版本升级流程（旧版 `0.1.0` / 早期阶段 → `0.2.0-rc.1`）

### 2.1 升级前强制备份（不可跳过）
升级前必须先完整备份当前代码版本标识、配置文件与 `data/` 目录下全部持久化文件：
1. 在管理台「运维总览 → 备份与配置」执行一次**在线备份**，或停止服务后离线复制以下 6 类数据文件到独立目录：
   - `data/long_memory.db`（连同 `-wal` / `-shm`）
   - `data/llm_budget.db`（连同 `-wal` / `-shm`）
   - `data/scheduler.db`（连同 `-wal` / `-shm`）
   - `data/proactive_state.db`（连同 `-wal` / `-shm`）
   - `data/account_modes.json`
   - `data/memory.json`
2. 对每个数据库备份执行完整性核验（`PRAGMA integrity_check`）或在管理台点击「恢复演练」（仅在独立临时目录演练，绝不覆盖现网库）。

### 2.2 自动迁移与向后兼容说明
- **`account_modes.json`**：旧版仅含 `account_modes`/`persona`/`group_policies` 时可平滑加载，缺失的新增策略自动取安全默认值（主动关闭、成本估算关闭、无付费白名单）。
- **`long_memory.db`**：schema v1 → v2 升级前会自动创建经 `quick_check` 验证的迁移前快照，并启用 `WAL` 模式。**注意：v1 → v2 属于单向前向结构迁移**；若需代码回退到仅支持 v1 的极早期版本，必须先停止服务并用升级前快照恢复 `long_memory.db`。
- **`llm_budget.db`**：自动补齐 `cache_source`、`count`、`last_ts`、`instance_id` 字段与索引，保留全部历史明细与日聚合记录；新增列具安全默认值，Phase 7 代码仍可只读兼容。
- **`scheduler.db` 与 `proactive_state.db`**：首次启动自动建表并启用 `WAL`。

---

## 3. 发布前只读配置自检

启动阶段与管理台「运维总览 → 配置自检」（`GET /api/config/self-check`）均提供**零外部网络请求、全脱敏**的只读自检，覆盖：
1. 核心配置完整性（`ADMIN_HOST` 回环约束、`ADMIN_TOKEN`、OneBot/LLM 配置）
2. 供应商与模型冲突检查
3. 付费模型授权状态
4. 本地目录与数据库可读性
5. 定时任务存储状态
6. 时区与免打扰时段合法性
7. 主动交互权限与频控配置
8. 语音与临时媒体策略完整性
9. 长期记忆迁移备份状态
10. 主动拒扰持久化库（`proactive_state.db`）健康
11. 在线备份源数据库完整性（`BackupManager`）

> 任何 `error` 级项目必须修复后方可放行上线；`warning` 级项目须由运维人员明确确认可接受。

---

## 4. 备份策略与三类回滚区分

请严格区分以下三种回滚，**切勿混用**：

| 维度 | 适用场景 | 执行方式 | 对用户数据的影响 |
|---|---|---|---|
| **1. 配置回滚** | 误改分群策略、人设预设、主动频控、额度或成本估算 | 管理台「运维总览 → 备份与配置 → 变更历史」先「对比版本」，确认后点击「回滚至 vN」（受 `expected_revision` 乐观锁与二次确认保护） | 仅恢复 `account_modes.json` 可热更新策略，**不影响**聊天记忆与账本；标注「需重启项」的环境变量变更需改 `.env` 并重启生效 |
| **2. 代码回滚** | 新版本逻辑异常但数据结构兼容（如 `v0.2.0-rc.1` ↔ `baseline/phase7-ops-recovery-stability-20261223`） | 停止服务 → 切换至上一个本地标签（如 `git checkout baseline/phase7-ops-recovery-stability-20261223` 或从离线 `.bundle` 恢复）→ 重启并跑 `/healthz` 与自检 | 保留当前 `data/`；若跨不可逆 schema 升级（如 v1 → v2），须同步执行“数据库恢复” |
| **3. 数据库恢复** | 数据库损坏、误删数据或跨不可逆 schema 回退 | **先停止服务** → 保留原损坏文件副本（严禁自动覆盖原始文件）→ 先用 `BackupManager.run_restore_drill` 在临时目录核验目标备份 → 清理旧 `-wal`/`-shm` → 复制已验备份覆盖目标 `.db` → 启动后复核隐私删除墓碑与自检 | 恢复至备份时间点；长期记忆恢复流程会应用隐私删除墓碑防止已删隐私复活 |

> 托管备份默认保存在私有目录 `data/backups/`（POSIX 权限 `0700`），**不挂载于任何管理台静态路由**，外部无法通过 HTTP 下载。

---

## 5. 正式上线前检查清单（Pre-Release Checklist）

- [ ] 仓库根目录 4 项门禁全部通过（全部 `templates/*.js` 语法检查、`tests/test_admin_js.cjs`、`compileall`、全量 `pytest`）。
- [ ] `git status` 干净，无 `.env`、`data/`、`personas/`、`*.log` 或临时测试目录进入版本库。
- [ ] `ADMIN_HOST` 为回环地址（`127.0.0.1` / `localhost` / `::1`），已配置高强度随机 `ADMIN_TOKEN`，远程访问仅经受控 HTTPS 反代并配置 `ADMIN_ALLOWED_HOSTS`。
- [ ] `GET /api/config/self-check` 无 `error` 项，所有敏感凭据未出现在日志、诊断或前端响应中。
- [ ] 如需非上海/非固定偏移 IANA 时区，Windows 目标环境已安装 `tzdata`。
- [ ] 付费模型白名单按需显式配置（默认留空），主动交互保持默认关闭，确认已设置全局与主动日额度上限。
- [ ] 若开启文件日志，已确认 `LOG_FILE`、`LOG_MAX_BYTES`、`LOG_BACKUP_COUNT` 与磁盘可用空间。
- [ ] 已保留至少最近两个可回滚代码基线标签与可验证离线 Git Bundle，并完成升级前数据备份。

---

## 6. 离线测试边界（尚未在真实生产环境验证的项目）

以下项目受限于离线验收边界，**进入受控灰度时必须实测验证**：
1. 真实 LLBot / OneBot 11 长时间断线重连与大流量群消息吞吐表现。
2. 真实云端 LLM 供应商（Gemini / OpenAI / DeepSeek / AGY）响应延迟、真实 Prompt Cache 命中率与真实账单核对。
3. 真实 GPT-SoVITS GPU 推理音色、切分停顿听感与并发负载表现。
4. Windows 虚拟环境在线 `pip install tzdata` 后的实机多时区与真实夏令时切换验证。
5. Linux `systemd` / `journald` 真实 7×24 长期运行与真实反代（如 Tailscale Serve）实机回归。
