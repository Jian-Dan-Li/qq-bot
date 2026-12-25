# Soma 虚拟人格状态系统 · Phase 1 维护手册

首次启用建议先选「影子」，核对作息、关系作用域和投递结果，再按第 9 节小范围灰度切「正式」。出现异常时，先在「角色状态 → 状态总览」切到「关闭」。存储故障按第 12 节处理。

## 1. 架构概览与设计目标

Soma 用本地规则模拟角色的身体、作息、心境和关系，给已有回复提供可选的语气建议。模拟核心原生使用 Python 标准库，零新增第三方依赖，零额外 LLM 调用。管理接口复用宿主的 Web 框架。实际注入的文字会占用原请求的输入预算。

~~~text
config.py → settings.py → policy.py（全局策略）
app.py 定时推进 ─┐
Worker 输入/回执 ├→ engine.py（协调、快照、提交、降级）↔ store.py（SQLite）
_admin_soma.py ─┘    ├─ clock.py → rhythm.py → body.py → mind.py
                     ├─ heart.py（事件分类、关系变化）
                     └─ expression.py → 动态上下文、可选语音提示
models.py 定义不可变状态、作用域和决策记录
~~~

宿主每轮先等 60 秒，启用时在线程中调用 `tick_once` 推进已存角色。输入和投递也可触发持久化推进。普通 `snapshot` 默认推算到当前时间，不写回。管理台读取已存身体和基础心境，按需计算今天的计划，不推进或创建角色。首次看到默认值时先看更新时间。

## 2. 运行模式与配置说明

| 模式 | 推进与记账 | 表达 |
|---|---|---|
| `off`（默认） | 启动时按路径延迟开库，跳过定时推进和对话处理；记忆失效仍可排队或执行 | 无注入、无语音提示，外部行为与影子模式逐字节一致 |
| `shadow` | 正常处理合格输入和确认投递，持久化状态 | 预演并保留候选建议（`would_*`），实际注入与语音提示均为 0，见 8.2 |
| `active` | 与影子模式共用状态 | 条件满足才提供建议，记录 `actual_*` |

`SOMA_MODE` 去首尾空白、转小写，空值取 `off`，其他非法值使配置校验失败。`SOMA_DB_FILE` 为空或未设时取 `SETTINGS_FILE` 所在目录下的 `soma.db`。路径变更需重新加载启动配置。

`account_modes.json` 的 `soma_policy` 覆盖启动默认值，整套策略跨角色共用；同文件的可选 `soma_rollout` 按账号保存小范围灰度配置，按第 9 节热更新。管理台保存后通知引擎热更新。恢复默认会清除**全部**策略覆盖，包括模式，恢复后的模式取决于启动配置。策略字段非法时逐字段回退默认值并标记 `soma_policy_invalid`，诊断报错，但不影响其他设置读写；显式保存合法策略可修复。

**灰度配置 Fail-Closed 保障**：
- 若 `soma_rollout` 字段完全缺失或为合法空配置 `{"accounts": {}}`，保持既有合法兼容语义。
- 若 `soma_rollout` 为显式 `null`、`accounts` 为 `null`、顶层格式损坏、存在未知顶层字段或非法账号键（无法确定受影响账号边界），系统标记全局损坏并将全部账号安全降级为影子模式、阻止任何正式 Soma 注入；普通单账号保存会被拒绝，仅在管理台显式确认重置整体灰度结构（`confirm_reset_corrupt=true`）后方可解除全局异常保护。
- 若仅单个或多个账号的配置损坏（含单账号显式 `null`、非法用户/群/角色 ID、`scope_mode` 或 `fallback_mode`），仅将受损账号降级为影子模式并阻止正式注入，其他合法账号保持独立；修改任一正常账号或仅修复其中一个受损账号（`update_soma_rollout_account`）时，严格保留其余受损账号的原始异常配置与降级保护，绝不跨账号清除异常保护。保存无关设置时亦原样保留原始异常配置（包括显式 `null`），绝不静默转为合法空配置。

**全局 Shadow 正式启用提示**：全局 `shadow` 模式下，已纳入白名单灰度条目的私聊、群聊或指定角色会进入正式启用状态，其余未命中会话保持影子运行。管理台总览明确区分「全局模式」「当前账号灰度」「当前角色状态（含按会话生效）」「正式启用条目（按配置条目统计，交叉项不代表去重人数）」及「其他会话回退」，并提供一键「全部关闭（Off）」入口停止全部 Soma 状态注入（保留已存角色状态与灰度名单）。

| 策略字段 | 默认 | 允许值（含端点） |
|---|---|---|
| `mode` | `off` 或启动值 | `off`、`shadow`、`active` |
| `timezone` | `Asia/Shanghai` | 可解析时区，1–128 字符 |
| `weekday_wake`、`weekday_sleep` | 07:30、23:30 | 24 小时制 `HH:MM` |
| `weekend_wake`、`weekend_sleep` | 09:00、00:15 | 同上 |
| `daily_jitter_minutes` | 20 | 整数 0–90 |
| `nap_enabled`、`nap_start`、`nap_duration_minutes` | true、13:00、40 | 布尔、`HH:MM`、整数 10–120 |
| `sleep_simulation_mode` | `light` | `light`、`natural` |
| `body_intensity`、`emotion_sensitivity` | 均为 0.7 | 0–1.5 |
| `emotion_recovery_speed`、`social_need_speed` | 均为 1 | 0.2–3 |
| `relation_speed` | 1 | 0.2–2 |
| `expression_influence` | 0.7 | 0–1 |
| `inject_enabled`、`voice_emotion_enabled`、`group_state_enabled` | 均为 true | 布尔 |

前端检查必填项、时间和时区格式、有限数值、范围及整数分钟。后端严格验证补丁，拒绝未知键、不可用时区、越界值、非有限数、用布尔冒充数字及非布尔开关。

策略实际变化会清空正式与影子两套近期表达历史，启用状态下重新计算计划；与作息无关的策略补丁不会重写已存角色，也不会提升角色版本。热切换经过 `off` 时，已有角色提升重置代次，未完成输入失效。热重启用会重设身体、心境及推进时间，跳过关闭期间的身体和基础心境补算。局部偏移和关系仍按自己的时间戳衰减。关闭后管理读取、记忆失效仍可访问已有库，显式重置或重排也能开库建库；关闭且无待执行失效时不会新建库文件。

## 3. 虚拟身体模型

`BodyState` 有 10 项指标，另存 `updated_at`。下表前八项范围均为 0–100。每格为「目标值 / 半衰期（小时）」。睡眠含午休，休整含睡眠、准备睡觉、娱乐、休息，用餐含三餐。

| 指标 | 初值 | 分段规则 |
|---|---:|---|
| `energy` 精力 | 80 | 睡眠 96 / 2，清醒 8 / 10 |
| `sleepiness` 困倦 | 15 | 睡眠 4 / 1.7，清醒 98 / 9 |
| `fatigue` 疲劳 | 15 | 睡眠 5 / 2，清醒 94 / 13 |
| `hunger` 饥饿 | 25 | 用餐 10 / 0.14，睡眠 92 / 14，其他 92 / 4 |
| `thirst` 口渴 | 20 | 用餐 12 / 0.25，睡眠 12 / 2，其他休整 12 / 0.9，其余 42 / 0.9 |
| `stress` 压力 | 20 | 休整 10 / 1.5，其他 48 / 10 |
| `comfort` 舒适度 | 75 | 目标 `96 - 0.32*fatigue - 0.38*stress - 0.10*hunger`，半衰期 0.8，使用本段新值 |
| `social_energy` 社交精力 | 80 | 休整 90 / 2，其他 74 / 2 |
| `sleep_debt` 睡眠债 | 0 | 模型允许 0–24 小时，推进限制在 0–23.5 |
| `asleep` 睡眠标志 | false | 睡眠或午休为 true |

**自然恢复**采用 `baseline + (prev - baseline) * 2 ** (-dt / half_life)`。时间差取非负值，身体的 `dt = 分段小时数 × body_intensity / 0.7`。清醒时困倦和疲劳再乘 `1 + 段初睡眠债 / 16`。固定目标下逐渐趋近目标，避免线性累积越界。

睡眠债按实际小时累加，睡眠每小时 −0.42，清醒 +0.18。显式传入活动且 `past_bedtime=True` 时清醒改为 +1，正常作息推进没有启用该分支。强度为零也会更新睡眠债和睡眠标志。饮水由用餐与休整降低口渴来模拟。

**离线推进**从上次推进时间起，按活动结束、当地午夜、每小时及 UTC 偏移变化切段。超过 90 天时从终点前 90 天的默认身体开始计算。引擎避免倒退推进，最后按当前活动校准睡眠标志。心境使用最终身体和整段时差。

**防刷屏**按账号和角色统计此前 60 秒内的全部投递行，跨会话合计。群聊已有 2 条、私聊已有 5 条就跳过本次身体交互。否则社交精力扣 `min(当前值 × 0.02, 系数 × body_intensity)`，群聊系数 0.25，私聊 0.6。正向互动另使压力乘 0.99，舒适度增加距 100 差值的 1%。该限制只约束身体变化。

## 4. 作息与生活节律模型

- **时区**优先复用调度器。支持 `UTC`、`Etc/UTC`、固定偏移（如 `UTC+08:00`，小时 0–23，分钟可省）和可用的 IANA 名称。Windows 等缺少系统 IANA 时区数据库的环境默认兼容 `Asia/Shanghai`（固定 UTC+8）、`UTC`、固定偏移与 `America/New_York`（2007 年以来的现代美国东部夏令时规则）；若部署主机需使用其他 IANA 时区，请安装系统时区库（Linux 通常自带 `tzdata` 操作系统包，Windows Python 环境可按需安装 `tzdata`）。不可用时区在严格校验时被拒并在管理台返回明确中文提示，非严格解析回退 UTC，正常北京时间不受影响。下一活动按时间戳比较，处理夏令时跳时和重复时刻。
- **每日计划**按当地日期区分周一至周五和周六日。账号、角色、日期和 `nonce` 经 JSON 编码、SHA-256 和局部随机数生成器产生 63 位种子，再分别抽取闭区间 `[-jitter,+jitter]` 内的起床和入睡偏移。种子、活动块、`nonce` 与前一日入睡分钟随 `rhythm_json` 保存。默认 `nonce=0`，手动重排当天将 `nonce` 加一，跨日时继承昨日已存入睡分钟，重启与夏令时切换均保留该计划；与作息无关的策略更新不重排也不提升角色版本。
- **跨午夜**先把不晚于起床的计划入睡时间加 1440 分钟，再施加偏移。起床限制在 0–1439，入睡限制在起床后 1–1440 分钟。显示值按 1440 取模。先检查昨日入睡时间减 1440 后是否仍晚于当前分钟，若是则延续娱乐或最后 30 分钟的准备睡觉。随后判定起床前或今日入睡后为睡眠。周末 00:15 属于该起床日的次日凌晨。
- **活动优先级**为上述跨日处理、睡眠、睡前 30 分钟、午休、起床后前 15 分钟、早餐至起床后 50 分钟、午饭 12:00–12:45、晚饭 18:00–18:50、休息 12:45–14:00 或 16:00–16:20、娱乐（18:50 起或周末 14:00 起），剩余时间周末或上午学习，工作日下午工作。区间左闭右开，相邻同类块合并。
- **事件**中 `planned` 标识计划块，`simulated` 是首次持久化推进、活动或日期变化时的默认生活事件，`system` 为允许的系统标签。时间线记录观察到的变化，不逐条补写离线活动。
- **睡眠表达**中 `light` 提示语气柔和，`natural` 提示轻声简洁。两者都要求完整回应，不挂起任务、不延迟发送、不拒答。

## 5. 心理与长期情绪模型

基础心境随身体变化。令 `T=(fatigue+sleepiness)/2`，`S=stress`，`E=social_energy`，睡着、睡眠、午休或准备睡觉时 `N=1`，其他为 0。`clip` 限制在 0–100。除愉悦度范围为 −100 至 100 外，其余六维均为 0–100。

| 维度 | 初值 | 恢复目标 |
|---|---:|---|
| `valence` 愉悦度 | 0 | `0.35*(comfort-75)-0.3*(S-20)` |
| `arousal` 唤醒度 | 40 | `clip(43+0.25*S-0.3*T-20*N)` |
| `stability` 稳定性 | 75 | `80-0.25*S` |
| `curiosity` 好奇心 | 55 | `60-0.25*T` |
| `security` 安全感 | 70 | `75-0.25*S` |
| `social_need` 社交需求 | 45 | `25+0.25*E` |
| `expression_need` 表达需求 | 45 | `clip(30+0.25*E-0.2*T-15*N)` |

按第 3 节公式保留惯性，半衰期 5400 秒，有效秒数乘 `emotion_recovery_speed`，社交需求再乘 `social_need_speed`。

**派生情绪**按下列顺序评分，`v,a,s,c` 依次为愉悦度、唤醒度、安全感、好奇心。基础推演的 `t` 在夜间条件成立时取 `max(T,80)`，否则取 T。局部投影时睡着取 80，否则取 T。

~~~text
兴奋  min(v,a-35)                    开心  a>=35 时 min(v,100-2*abs(a-52))，否则 0
满足  min(v,55-a)                    生气  s>=40 时 min(-v,a-30)，否则 0
委屈  min(-v,65-s)                   低落  min(-v,75-a)
焦虑  min(a-30,85-s)                 无聊  min(45-a,50-c)
疲倦  t-45                           平静  12
~~~

最高分为主情绪，同分按上列逐行从左到右的顺序。次高分严格大于 12 才显示次情绪。平静强度为 0，其他为 `min(1,max(0,最高分-12)/48)`。

**会话反应**仅在合格输入且对话情绪开启时写入。愉悦、唤醒、紧张偏移和活动密度先向零恢复，半衰期 1800 秒，时间乘情绪恢复速度。按优先级取增量，关怀意图 `(2,-4,-12)`、正向事件 `(22,8,-3)`、负反馈或拒绝 `(-8,6,8)`、道歉 `(5,-3,-9)`、其他全零。每项偏移加 `增量 × emotion_sensitivity / (1+衰减后密度)`，限制在 ±45，密度加 1 至多 20。读取时前两项相加，安全感减紧张偏移，限制到各自范围后重新派生情绪。

`_persona_engine.py` 的 `EmotionStateStore` 按账号和会话管理短期表达，默认半衰期 600 秒、存活期 1800 秒。Soma 不把它的结果再次作为事件计分，也不把局部偏移写进基础心境。用户倾诉触发关怀处理，用户的情绪标签不会直接赋给角色。

## 6. 关系模型与六阶段曲线

六项均为 0–100。慢变量熟悉度、信任度、亲近度初值分别为 0、50、0，久不互动不扣信任。快变量舒适度、委屈、紧张分别向 60、0、0 恢复，半衰期为 4、6、2 小时。衰减从更新时间与上次互动时间的较晚者起算。

| 事件类别（共 11 类） | 基础增益 | 附加作用 |
|---|---:|---|
| `greeting`、`normal_chat`、`farewell` | 0.12 | 问候、普通交流、告别 |
| `gratitude`、`positive_feedback`、`praise`、`comfort_kindness` | 0.65 | 感谢、肯定、赞美、善意安慰，归为正向 |
| `apology` | 0.12 | 委屈乘 0.45，紧张乘 0.4 |
| `negative_feedback`、`rejection` | 0 | 舒适度 −2，委屈 +4，紧张 +6 |
| `stop_request` | 0 | 无额外惩罚 |

`HeartEngine.classify` 跳过空文本、非聊天任务、非指向机器人、已标记的引用、转发和机器人文本，以及命令、总结、日报、复读、记忆抽取、管理、严肃或技术问题和玩笑意图。文本规则另排除引用符号、转发标记、特定否定澄清、玩笑标记、自评、代码报错等。通过过滤后，倾诉和求安慰归普通交流，其他按规则整串匹配，未命中保留问候或告别意图，否则归普通交流。

这些是有限规则。Worker 显式传入插话和纯引用标志，未逐项传入所有转发或机器人标志。群旁观插话不计关系。输入分类为空仍可能读取已有状态并生成表达建议。

每个关系目标同类事件距上次生效不足 120 秒时忽略计分（`HeartEngine.apply` 幂等）。按策略时区的自然日累计，`g=max(0,min(4-当日已用,基础增益×relation_speed×阶段系数))`。熟悉度、信任度、亲近度、舒适度依次增加 `g、0.55g、0.90g、1.2g`，再计入表中作用并限制范围。事件幂等见 8.3，冷却不会撤销输入反应或替代身体限流。

**六阶段关系曲线**（`RELATION_STAGES`，阈值左闭右开，基于有效综合分）：

| 阶段码 | 名称 | 综合分区间 | 阶段增益系数 |
|---|---|---|---:|
| `acquaintance` | 初识 | [0, 10) | 1.00 |
| `warming` | 逐渐熟悉 | [10, 25) | 0.75 |
| `casual` | 自然随意 | [25, 45) | 0.50 |
| `close` | 比较亲近 | [45, 65) | 0.28 |
| `familiar` | 高度熟悉 | [65, 85) | 0.14 |
| `bonded` | 长期稳定亲近 | [85, 100] | 0.08 |

综合分 `relation_score = (.45×熟悉度 + .35×亲近度 + .20×max(0,(信任度−50)×2)) × (1 − .25×min(1,(.6×紧张+.4×委屈)/100))`，限制在 0–100。紧张与委屈只温和压低进度，不会抹去已获得的成长；久不互动不扣信任。阶段系数递减，早期日常交流升温平滑，高度熟悉与长期稳定亲近需要持续互动；管理台列表展示的 `stage_code`、`stage_label`、`stage_desc` 与阶段一致，且不含亲密/强迫类措辞。

**`interaction_count` 与 `scored_count`**：每条不同且确认的核心投递都使 `interaction_count` 与 `last_interaction` 前进；`scored_count` 仅在真正产生正增益或负反馈/道歉效果时递增，处于 120 秒同类冷却或已达当日增益上限时不增。重放同一事件严格幂等，不重复计数也不提升行版本。跨自然日后两项均可继续增长。

关系只影响表达。不得据此羞辱、索取补偿、施加情感压力、拒绝正常服务或忽视停止请求。

## 7. 账号、稳定角色 ID 与四级隔离代次

`resolve_stable_persona_id` 依次选择有效群预设 `preset:<id>`、群专属文本对应的 `group:<gid>`、有效的全局活跃预设 `preset:<id>`，最后回退 `default`。使用稳定 ID 寻址，显示名称仅供选择。

所有状态键先限定 `(account_id, persona_id)`。同一角色共用身体、基础心境、作息和生活时间线，包括有限的身体交互影响。私密文本、会话偏移和成员关系不得跨群、跨账号传播。

| 范围 | `scope_key`（局部心境） | `target_key`（关系和事件） |
|---|---|---|
| 私聊 | `private:<uid>`，缺会话键时取发送者 | 同左 |
| 群氛围 | `group:<gid>` | 缺发送者时为空，不计关系 |
| 群成员 | 同群共用群氛围 | `group:<gid>:user:<uid>` |

同一用户的私聊与各群关系独立。VIP、白名单和队列优先级均不赋予高关系。关闭 `group_state_enabled` 后跳过群对话的 Soma 处理，已有记录保留。

**四级隔离与代次令牌**：`soma_generations` 以 `(account_id, persona_id, scope_key, target_key)` 为主键保存 `epoch`，分别对应账号、角色、会话范围、单个关系四级，每级 15 位打包为 `generation_token(scope)` 并在轮首读取。祖先代次提升会使后代未完成输入失效，兄弟目标互不影响；确认投递时令牌必须完全相等，否则视为过期。轮询/灰度变更同样按受影响层级提升代次。

**重置不复用旧版本**：`soma_relation_revisions` 按 `(account_id, persona_id, target_key)` 持久化 `last_revision` 高水位，重建关系时取 `max(旧版本, 高水位)+1`。因此清除用户 A 的关系只删除 A 的目标行、局部心境和未完成输入并提升 A 的目标代次，不会取消用户 B 的正在生成回复，也不会让 A 新生成的关系复用已删除的旧版本号；角色级 `reset_generation` 不受单条关系重置影响，而角色/账号级重置会提升其下全部后代代次。

## 8. 与大模型上下文、缓存、语音、Worker 及记忆系统的协作

### 8.1 多因素表达优先级与 `factors`

Worker 为 `chat`、`ask` 准备状态，运行时仅允许 `chat`、`ask`、`chime` 用途携带建议。须快照有效模式为 `active`（全局 `shadow` 下也可由灰度命中）、全局策略非 `off`、健康为 `ok`，开启 `inject_enabled` 和对话 `emotion_enabled`，影响强度非零且非 `raw`。关闭表达不等于关闭关系记账。

| 意图 | Token 上限 |
|---|---:|
| `emotional_venting`、`comfort_seeking`、`seeking_comfort` | 160 |
| `casual_chat`、`greeting`、`daily_share`、`sharing_daily`、`playful_banter`、`teasing_joke`、`brief_ack`、`short_ack`、`farewell` | 90 |
| `serious_question`、`study_tech` | 40 |
| 其他意图或构建器收到非 `chat` 任务 | 0 |

按下列严格优先级取首个匹配项（不再是单一「亲近度 ≥65」跳变）：

1. **严肃/技术**：`serious_question`、`study_tech` → `clear`，只强调准确完整，不套用亲密或慵懒语气。
2. **关怀**：`emotional_venting`、`comfort_seeking`、`seeking_comfort` → `caring`，先理解感受、尊重节奏。
3. **身体**：显著困倦/疲劳 → `gentle`（`body_summary=sleepy`），低社交精力或饥饿 → `brief`（饥饿时 `body_summary=hungry`）。
4. **心境**：稳定性/安全感偏低或关系紧张 → `restrained`；好奇心高 → `expressive`；表达/社交需求低 → `brief`；主情绪显著 → 对应语气 `expressive`。
5. **关系阶段渐变**：`_STAGE_WEIGHT` 随阶段平滑提高敏感度，`_RELATION_TONES` 提供六档分寸；紧张度 >0.25 时改用克制文案，否则按阶段给出 `warm` 与 `relation_summary=<stage_code>`；未达阈值则 `low_salience`。

`expression_influence` 平滑缩放各信号阈值；为 0 时仅停止低显著建议。建议文案均为预置短句，不含对话内容、内部字段名或数字。

`factors` 以逗号连接最多 6 个去重标签，只允许白名单 `EXPRESSION_FACTORS`：`serious_tech`、`caring`、`sleepy`、`low_social_energy`、`hungry`、`mood`、`low_stability`、`curious`、`concise`、`reserved` 与 `relation_{acquaintance,warming,casual,close,familiar,bonded}`；末项固定为当前关系阶段标签。决策记录仅保留该白名单词表。

状态指纹含意图桶、阶段码、身体带、主情绪、强度带与稳定性带；最多保留 256 个作用域的近期表达历史，每作用域最近 3 条中指纹相同或建议文案相同均抑制（`repeated`）。计划估算为建议字符数的两倍。`ContextBuilder` 最后分配空间，去首尾空白后按 `非 ASCII 字符数 + ceil(ASCII 字符数/4)` 估算。超出分层预算或字符数加 2 超过剩余空间时整段舍弃，标记 `trimmed_sections`。保留时放在动态输入的必需内容之前，不改 `stable_prefix` 和 `persona_hash`。

请求合并键 `RequestKey` 包含账号、会话类型与目标、发送者、角色哈希、用途、模型、提示版本、输入与媒体摘要、历史版本、清空代次、记忆指纹，以及仅在实际注入时追加的 `soma_fingerprint`。

### 8.2 影子与正式模式的精确区别

影子模式仍按完整优先级算出候选建议，但只写入候选字段：`would_inject`、`would_use_voice_hint`、`would_expression_tendency`、`would_body_summary`、`would_relation_summary`、`estimated_candidate_tokens`、`candidate_guidance`，生成候选时 `skip_reason="shadow"`，被自身近期候选抑制时 `would_inject=False`、`skip_reason="repeated"`。正式字段保持 `inject=False`、`guidance=""`、`estimated_tokens=0`、`actual_injected=False`、`actual_tokens=0`，因此实际注入 token 为 0、不提供 Soma 语音提示。

两套近期表达历史完全独立：影子提交只写 `_shadow_history`，正式提交只写 `_history`；重复抑制互不参考，记忆失效与策略变更同时清空二者。影子模式照常记账输入、关系、身体和决策诊断（`mode=shadow`，`would_*` 有值、`actual_*=False`），因此外部 LLM 提示、TTS 调用及文本/语音/图片发送与 `off` 模式逐字节一致。

### 8.3 部分投递记账与事件幂等

回执须 `status="ok"` 且 `retcode` 为整数 0（仅有 `retcode` 视作成功，空回执不确认）。整轮结束时复核连接、授权账号、角色、策略版本与灰度版本、健康与四级代次令牌；仅核心文本/语音已确认且仍有效的轮次提交一次 `on_delivery_committed`，事务内匹配未失效 `input` 行、插入唯一 `delivery` 行后更新关系和身体。去重依赖保留中的事件行。

九类投递场景与六种结果（诊断 `delivery_result`）：

| 场景 | 结果 | 是否提交核心记账 |
|---|---|---|
| 多气泡全部成功、文本与语音均成功 | `ok` | 是 |
| TTS 失败后文字回退且无不确定回执 | `fallback_text` | 是 |
| 第 2 个气泡或语音回执不确定、部分气泡失败、核心发送后代次/切换取消但仍有效 | `partial` | 是 |
| 核心文本/语音全部回执不确定 | `uncertain` | 否，释放未完成输入 |
| 核心文本/语音全部明确失败 | `failed` | 否，释放未完成输入 |
| LLM 失败、轮中被重置/切模式/切角色/改灰度，或核心发送后 Soma 代次失效 | `cancelled` | 否，释放未完成输入 |
| 仅贴纸成功、核心文本/语音从未确认 | `ok`（诊断） | **否**，绝不记入核心投递或关系 |

多气泡与语音合计一次；语音回执不确定时不补发文字。贴纸成功仅计入贴纸维度，缺少已确认核心投递时必不调用 `on_delivery_committed`，不会误记为 `partial` 或提升关系。

### 8.4 统一记忆删除/纠正联动

`soma_event_contributions` 逐事件保存 `(dv, da, dt)` 与 `source_memory_id`。删除/纠正记忆时按账号、可选会话及来源或证据 ID 标记事件与贡献失效，按贡献差值回滚局部心境并限制范围；无贡献行的旧事件回退为清零，同时清除对应的正式/影子表达历史并提升受影响代次。

- **单条聊天消息**：按明确 `source_memory_id` 精确失效；旧格式空 `source_memory_id` 不会扩大为清空整个会话，除非显式 `scope_clear=True`。
- **多证据长期事实**：聊天删除指令与管理接口均传入该事实的全部 OneBot 证据事件 ID，逐条失效；绝不用整数事实 ID 冒充证据 ID，也不波及同会话其他证据。
- **清空会话**：删除该账号该会话的局部心境，失效范围及其群成员 `group:<gid>:user:<uid>` 事件与贡献，清除表达历史并提升会话代次。
- **清空账号**：失效该账号全部事件与贡献，删除全部局部心境、表达历史并提升账号代次；不影响其他账号。
- **单条关系重置**：仅删除目标关系与该私聊局部心境，失效该目标事件/贡献和未完成输入并提升目标代次；群成员重置不影响同群其他成员、其他群、该成员私聊、其他角色或账号。
- **角色重置**：重建身体/心境/作息，清除局部心境、时间线、贡献与未完成输入，提升角色代次。
- **关闭或降级期间**：失效请求写入内存队列与 `soma_pending_invalidation` 表，`invalidate_memory_events_status` 明确返回 `ok/queued/degraded`；恢复可用或重新启用时按队列重放，关闭期间删除的状态在重启后不会复活。

联动不逆算已经发生的身体或关系变化。记忆与 Soma 分库存储，联动异常需单独排查。

### 8.5 AGY 会话连续性与语音

AGY 会话轮换键只依赖 `memory_session_key` 与 `persona_hash`（人设正文、清空代次）；Soma 的身体、心境、作息和关系等动态状态不进入这两个键，只在实际注入时进入 `RequestKey.soma_fingerprint` 做缓存区分。因此连续数十轮中 Soma 指纹随状态变化也不会造成 AGY 会话误轮换；显式清空、短期记忆清空、稳定角色切换或真实人设修改仍按既有规则轮换，私聊/群聊/不同成员会话彼此隔离。

**语音**仅从可用集合选择提示，受 `voice_emotion_enabled` 控制。正式模式保留已有显式选择，其次考虑模型返回情绪。进入对齐逻辑后，非普通的文本推断、适用的安慰音色和非普通的短期情绪映射优先，Soma 仅在普通或无匹配时补位，且策略版本须仍有效。提示来自计划，文字裁剪与语音选择分开判断。提示不强制发送语音。

## 9. 移动端 PWA 管理台与接口

登录后进入「角色状态」，先确认在线授权账号和角色。状态总览可切模式、看身体、基础心境、今日计划及最近 8 条生活事件。关系管理可筛选、搜索和重置。作息设置可保存时间、重排今日或重置身体与心境。人格参数可调强度和开关。决策诊断显示意图、倾向、注入估算、投递结果与跳过原因。

**搜索只过滤列表。**「清空当前范围关系」按所选角色及会话类型清空，选择全部会覆盖私聊和群聊。作息和参数表单的「恢复默认」都会重置整套策略。

所有接口经 `_validate_host` 和 `_check_auth`，拒绝未授权 Host 和非法绝对形式请求目标。服务端检查活跃账号，分派前后核对连接及授权。PWA 发送 `X-Soma-Account`，省略时服务端采用当前账号。POST 要求 JSON 对象，最多 4096 字节，读取限时 5 秒。

| 方法与路径 | 参数与用途 | 返回要点 |
|---|---|---|
| GET `/api/soma/status` | 可选 `persona_id`，默认当前全局角色 | 角色列表、健康、身体、心境、无种子的计划、时间线、`revision`、`reset_generation` |
| GET `/api/soma/relations` | 可选 `persona_id`、`chat_type`（空、`private`、`group`）、`search`（≤128 字符，键或标签子串）、`page`（默认 1，最大 10⁹）、`page_size`（默认 20，超过 50 截至 50） | `total`、`items`、分页、健康与关系集合版本，按最近互动倒序 |
| GET `/api/soma/policy` | 读取全局策略 | `policy`、`defaults`、配置历史 `revision` |
| GET `/api/soma/rollout` | 读取当前账号灰度配置 | `rollout`（仅当前账号字段及允许列表，不含其他账号）、脱敏 `effective_scope_summary`、`revision` |
| GET `/api/soma/diagnostics` | 可选 `persona_id`、`limit`（1–100，默认 30） | 健康、倒序决策（含 `would_*`、`actual_*`、`factors`）、`token_measurement=estimated` |
| POST `/api/soma/mode` | `mode` | 模式与新配置版本 |
| POST `/api/soma/policy` | `policy` 补丁，或 `reset_defaults=true` 且 `confirm=true` | 策略与新配置版本 |
| POST `/api/soma/rollout` | 可提交 `scope_mode`、`fallback_mode`、`active_private_users`、`active_personas`、`active_groups` 的任意子集 | 更新后的 `rollout`、`effective_scope_summary`、`revision` |
| POST `/api/soma/relations/reset` | `persona_id`、`confirm=true`，可选 `target_key`、`chat_type`，同时传入时类型须一致 | `cleared`，省略目标则按类型或全部清空 |
| POST `/api/soma/rhythm/regenerate` | `persona_id`、`confirm=true` | 新角色版本和重置代次 |
| POST `/api/soma/state/reset` | `persona_id`、`confirm=true` | 新角色版本和重置代次 |

所有 POST 均应带 `expected_revision`。接口允许省略，传入时必须是非负整数。模式、策略与灰度用配置历史版本，重排与身体重置用状态版本，单条关系用行版本，批量清空用列表顶层版本。版本过期、账号或连接变化可返回 409。参数或确认错误返回 400，服务不可用或部分存储操作失败返回 503。读接口可能返回降级快照，须检查 `health`。

### 小范围灰度发布（`soma_rollout`）

`soma_rollout.accounts` 按账号保存 `scope_mode`（`global`/`scoped`）、`fallback_mode`（`off`/`shadow`）、`active_private_users`、`active_personas`、`active_groups`；接口只读写当前账号条目，不序列化其他账号。私聊与群目标必须为纯数字标识且分别属于 `allowed_private_qq`、`allowed_group_ids` 允许列表；角色目标使用稳定角色 ID 格式，非法目标、未知键或非法模式均返回不含输入内容的 400。显式添加目标时 `scope_mode` 默认为 `scoped`，否则为 `global`。

**优先级（从高到低）**：

1. 全局 `mode=off` 覆盖一切灰度目标；`group_state_enabled=false` 使所有群会话为 `off`，优先于群目标。
2. 全局 `mode=shadow`：命中目标 → `active`，其余 → `shadow`。
3. 全局 `mode=active` 且账号 `scope_mode=scoped`：命中目标 → `active`，其余 → `fallback_mode`（`off` 或 `shadow`）。
4. 全局 `mode=active` 且 `scope_mode=global`：全部 `active`，保持旧行为。
5. 私聊/群目标即使被列入，也必须通过访问检查；未配置灰度账号不受其他账号配置影响。

**建议步骤**：① 全局切 `shadow`，用状态总览和决策诊断核对表达候选与投递；② 在 `/api/soma/rollout` 只添加一个私聊用户、一个稳定角色或一个允许群作为 `active` 目标，确认 `effective_scope_summary` 只报数量、不暴露具体标识；③ 设置 `scope_mode=scoped` 与保守 `fallback_mode=shadow`（或 `off`），逐步扩大目标列表；④ 需要全量时再提升全局 `mode=active` 或恢复 `scope_mode=global`。每次灰度变更热生效并提升受影响代次，飞行中的旧回复会被中止；异常时随时全局切 `off` 立即止血。

重排只更新今日计划。重置身体与心境同时重建作息、清除局部心境、时间线及近期表达历史，保留关系并提升角色重置代次。清空全部关系与重置状态在角色已存在时提升角色重置代次并使该角色未完成输入失效；单条关系重置或按会话类型批量清空只提升受影响目标代次并失效对应未完成输入。

前端通过 `adminFetch`、`AbortController`、请求序号和 `authGeneration` 约束请求。切账号、角色、页签及跨标签页登出时取消旧请求或忽略旧响应，登出清空界面和计时器。总览可见时每 15 秒尝试刷新，页面隐藏、正在请求或编辑相关控件时跳过。中止请求不能撤销已经完成的服务端写入。

## 10. SQLite 结构、Schema 迁移与备份恢复

`SCHEMA_VERSION = 2`，`SOMA_TABLES` 共 10 张表。下表 `K` 展开为 `account_id, persona_id` 两列。时间戳为 REAL，版本、代次、计数、事件及时间线行号、失效标志为 INTEGER，连续指标为 REAL，标识、类别、日期、JSON 和元数据键值为 TEXT。

| 表 | 主键 | 其余字段 |
|---|---|---|
| `soma_meta` | `key` | `value`，保存 `schema_version`、会话代次和角色关系集合版本 |
| `soma_personas` | K | `body_json, mind_json, rhythm_json, revision, reset_generation, last_advanced_at, updated_at` |
| `soma_chat_states` | K, `scope_key` | `chat_type, valence_offset, arousal_offset, tension_offset, activity_density, last_message_at, updated_at` |
| `soma_relations` | K, `target_key` | `chat_type, familiarity, trust, closeness, comfort, hurt, tension, last_interaction, interaction_count, scored_count, daily_date, daily_gain, cooldowns_json, revision, reset_generation, updated_at` |
| `soma_events` | `id` 自增 | K, `scope_key, phase, stable_event_id, event_category, source_memory_id, invalidated, created_at` |
| `soma_timeline` | `id` 自增 | K, `timestamp, activity, event_type, summary` |
| `soma_generations` | K, `scope_key, target_key` | `epoch, updated_at`（四级代次） |
| `soma_relation_revisions` | K, `target_key` | `last_revision`（已删除目标的版本高水位） |
| `soma_event_contributions` | K, `scope_key, stable_event_id` | `target_key, source_memory_id, dv, da, dt, created_at, invalidated` |
| `soma_pending_invalidation` | `account_id, scope_key, memory_id` | `created_at`（关闭/降级期间的待执行失效） |

事件的 `scope_key` 实际存目标键。唯一约束为 `(K, scope_key, phase, stable_event_id)`，冲突忽略，`invalidated` 默认 0。索引为 `soma_event_time`、`soma_life_time`、`soma_relation_recent` 与贡献时间索引 `soma_contrib_time`。首次启用后的首次维护推进及此后相隔至少 3600 秒的维护推进以 ≤500 行短事务分批清理：早于 30 天的事件与贡献、早于 14 天且中性偏置的会话状态、每角色超过 10000 行的历史事件；未完成输入与持久化 `soma_relations` 永不因过期被删。时间线每次追加后保留每角色最新 48 行。

**开库与逐步迁移**。引擎和存储各用可重入锁。连接允许跨线程，`busy_timeout=5000` 毫秒，开启外键检查。现有文件先只读预检 `quick_check` 与版本，再启用 WAL。写事务使用 `BEGIN IMMEDIATE`，纯读使用 `BEGIN DEFERRED` 且禁止写操作，嵌套操作共用外层事务，异常回滚。事务内创建 `soma_meta`，版本缺失视作 0：0→1 执行 `_SCHEMA_V1` 建基础六表与两个索引；1→2 执行 `_SCHEMA_V2` 建 `soma_generations`、`soma_relation_revisions`、`soma_event_contributions`、`soma_pending_invalidation` 及贡献索引，最后写入 `schema_version=2`。`soma_relations.scored_count` 列和 `soma_relation_recent` 索引以幂等方式补齐，使已有 v1/v2 库平滑升级而不额外提升版本号。当前无更高版本：大于 2 的库（含未来 v3 格式）直接拒绝打开并标记 `unsupported_schema`，绝不修改原文件；低于当前版本的旧文件可用 `schema_report()` 检出 `schema_missing/schema_version` 并在写开库时升级。禁止手工改版本号降级，代码回滚不会自动降级数据库。

`schema_report()` 完整核对 `quick_check`、10 张表、必需列（含 `scored_count`）、主键、索引与唯一约束；备份验证要求 `schema_version == SCHEMA_VERSION` 且必需表齐全。

**在线备份与独立恢复演练**

1. 宿主将配置的库注册为 `soma.db`。`BackupManager` 默认启用，间隔 24 小时，每来源保留 5 份，最长 30 天，总量目标 128 MiB。调度由宿主负责。清理会保留各来源最新通过验证的快照，最新验证失败则跳过该组。
2. 可经 `POST /api/ops/backups/action` 发送 `{"action":"backup"}` 备份现有受管来源。只需单库时，内部调用 `manager.create_backup("soma.db")`。SQLite Online Backup 每批 50 页，进度回调检查 60 秒期限。临时副本通过 `integrity_check` 和必需表检查后原子发布。禁止运行中单拷主库。
3. 用 `GET /api/ops/backups` 确认快照已列出且验证通过。必需表为 `soma_meta`、`soma_personas`、`soma_relations`、`soma_generations`；备份校验还核对 `schema_version == 2`，恢复前仍需另核对全部 10 张表与版本。
4. 向同一操作接口发送 `{"action":"drill","filename":"<列表中的快照文件名>"}`。`run_restore_drill` 将快照复制到独立临时目录，执行完整性检查并统计各表行数，返回 `ok` 与 `row_counts`。HTTP 成功响应仅报告 `ok`。演练不覆盖在线库，也不验证模型体验。

## 11. 常见故障排查清单

| 现象 | 按顺序检查 |
|---|---|
| 状态没有注入 | 确认当前账号、角色、正式/灰度模式、健康和群开关。查 `disabled`（模式、raw、注入开关）、`filtered`（意图、情绪开关、影响强度等）、`low_salience`（未达阈值）、`repeated`（近期重复）、`shadow`（仅影子候选）、`unavailable`（存储降级）。无跳过原因仍未注入时核对用途、动态空间和估算预算。 |
| 返回 409 | 刷新账号和该资源版本，核对目标及范围，确认原操作是否已生效，再决定是否重试。定时推进、策略/灰度变更也能改变版本。 |
| 时区告警或时间显示异常 | 检查整套策略是否合法、运行环境能否解析时区；非法字段会回退默认并触发自检报错。缺少 IANA 数据时可用内置回退或固定偏移，固定偏移不跟随夏令时。浏览器显示横线时另查本地时间格式支持。 |
| 清记忆后关系仍在 | 核对删除类型、证据 ID 和会话范围；单条/多证据失效与范围清空的边界见 8.4。失效只阻止旧事件继续提交，不逆算已形成的关系数值；确需清除关系时另用关系管理。 |
| 语音未切情绪 | 核对实际是否走语音、正式模式、语音联动、可用情绪名称和高优先级选择。诊断中的语音倾向无法证明最终合成使用了该情绪。 |
| 总览与对话不一致 | 总览显示保存的基础心境，对话叠加会话偏移。检查更新时间和最近推进时间；关系列表按当前时间只读衰减显示，与存储值可能不同。 |
| 503、降级或损坏 | 查健康状态 `code`、剩余磁盘、目录权限、锁竞争、Schema 报告与备份验证结果。启用时缺库会有 `uninitialized` 告警；`busy` 表示写锁竞争。损坏按第 12 节处理。 |

## 12. 健康状态、损坏保护、非阻塞执行与回滚

**完整健康状态**（`status` 与 `code` 对齐）：`uninitialized`（已启用但库尚未创建）、`disabled`（全局关闭）、`ok`、`busy`（写锁/数据库忙）、`degraded`（暂时性存储或失效排队故障）、`schema_missing`（缺表、缺列、缺索引/唯一约束或版本号偏低）、`invalid_data`（元数据版本或解码非法）、`corrupt`（`SQLITE_CORRUPT`、`SQLITE_NOTADB`、`quick_check` 异常等）、`unsupported_schema`（版本高于当前）、`stopped`（引擎已停止）。健康还汇报 `db_ok`、`corrupt_detected`、各资源行数及未执行失效数。

`SQLITE_CORRUPT`、`SQLITE_NOTADB`、完整性快检异常或匹配损坏特征的错误会触发损坏保护。存储拒绝继续使用已标记损坏的连接，引擎保留损坏标志，不自动删除、改名或重建原库；仅当文件本身恢复完整并通过 `verify_health()` 才可能重开。其他受保护的存储、SQLite 和系统 I/O 异常进入对应 `degraded/busy/schema_missing/invalid_data/unsupported_schema`。引擎返回空快照、空结果或失败标志，停止提供表达建议。

**无虚假恢复**：`tick_once()` 不再因一次成功推进就清除降级状态，只有 `verify_health()` 完成全量 `schema_report()` 校验（10 张表、列、主键、索引、唯一约束与版本）后才允许回到 `ok`；存在待执行失效时也不会误报恢复。自检与备份同样检查 Soma 结构及版本，单库损坏不中断其他库的受管备份。

**非阻塞事件循环**：Soma 为阻塞 SQLite 工作保留专用单线程执行器 `run_async()`，管理接口与记忆失效均经该执行器或 `asyncio.to_thread` 调度；事件循环心跳不会被写锁竞争或长事务卡住。写锁空闲优先由 `BEGIN DEFERRED` 读事务服务，读事务内写入直接拒绝。

**回滚步骤**：

1. **快速停用**。在状态总览切 `off`，刷新策略确认生效。即使模拟存储失效，设置仍可先行保存。损坏徽章可能继续显示。关闭模拟不会关闭所有文件句柄。
2. **配置回滚**。从配置历史核对并恢复已知正常策略，检查启动值和持久化覆盖。恢复默认可能重新启用模拟。
3. **代码回滚**。选取与当前 Schema 和设置格式兼容的已验收版本，按既有发布流程回退。代码回退不会自动还原数据库。
4. **数据回滚**。先完成独立演练。经授权停写并关闭所有连接，隔离保留原主库和存在的 `-wal`、`-shm` 文件。将验证过的独立快照恢复到配置位置，禁止混入旧侧文件。核对权限、版本、表与完整性，再以新引擎从影子模式验收。记录快照之后可能丢失的状态和去重记录，核查记忆删除是否需要重新联动。

## 13. 安全与隐私红线

- Soma 默认不存聊天原文。坚持零敏感文本落盘，事件只写类别、标识、阶段、时间和失效信息，生活摘要由通用活动模板生成。禁止把对话、引用、人设正文、凭据、参考音路径或上游错误正文塞入标识、摘要和诊断。
- 库内存在原始账号、作用域、目标及事件标识，备份具有同等敏感性。关系标签为目标键 SHA-256 的前 12 个十六进制字符。管理响应仍可包含账号、角色、显示标签和实际目标键。禁止公开原始响应、搜索 URL、截图、数据库或备份。
- 决策仅存内存，最多 512 条，标识摘要化，字段按白名单保留。诊断接口去掉每条记录内的账号和角色标识，顶层仍有查询范围。管理健康接口不披露全局计数。重启后决策历史丢失。
- 管理服务只绑定回环地址，远程访问使用受控 HTTPS 代理和 Host 白名单。保持同源脚本、CSP、安全 DOM 和登出清理。禁止借 Soma 绕过退订、免打扰、白名单、付费模型限制或投递权限。

## 14. Phase 1 边界与明确不实现清单

Soma 不自主发消息、不创建外发任务、不调用外部工具或控制设备。虚拟活动不构成真实经历。没有成人内容层、真实生理模拟或硬件玩具层，不跨会话透传私密内容。外部发送、语音合成和模型选择由宿主负责。Soma 自身的写入限于本地状态及宿主配置等维护数据。

## 15. 后续扩展指南

Phase 2 可在 `rhythm.py` 增加通用活动，在 `heart.py` 扩展保守分类，在 `expression.py` 增加可裁剪建议。同步更新枚举、诊断白名单、前端标签及边界测试。新增参数使用带默认值的仅关键字参数，保留公共位置参数顺序、旧 JSON 默认值、稳定角色键和接口语义。

新增持久化字段须提供事务迁移和旧库样本测试，核对备份、诊断必需表及回退版本兼容性。继续按输入和确认投递分阶段去重，保留重置代次和内存上限。新增同源脚本时核对静态白名单、HTML 加载顺序、前端测试和 CI。

## 16. 离线测试与合成性能测试边界

在仓库根目录使用系统临时目录和合成数据。`tests/test_soma_*.py` 覆盖身体推进、跨日及夏令时、心境、关系、持久化、管理鉴权、模拟回执、缓存、记忆失效和损坏降级。可用以下命令做专项回归。

~~~powershell
python -m pytest -q tests -k soma
node tests/test_admin_js.cjs
~~~

合成性能测试可固定时钟与种子，分别改变角色数、群突发量、离线跨度和并发写入量。记录样本规模、运行环境、推进及提交耗时中位数和 P95、锁等待、重复提交数、主库与 WAL 增量。区分冷启动和稳态，逐项检查计分上限与隔离。

这些测试只能说明本地规则、模拟集成和指定负载下的表现。它们不能证明真实模型会采纳提示、语音听感自然、线上回执可靠或生产容量达标。真实体验需另行授权验证。

## 17. 运维检查与日常维护清单

- [ ] **启用或升级前**核对有效策略、时区、库位置与权限，确认可用快照和兼容回退版本。先用影子模式检查作用域和回执。
- [ ] **每日**核对健康、模式、最近推进时间和投递异常。关闭时无需期待持续推进。检查最近一次备份是否包含已初始化的 Soma 库。
- [ ] **每周**检查磁盘、WAL 增长及锁竞争。必要时使用受管的 `run_wal_maintenance`，仅对审计正常的库执行被动检查点，禁止手删 WAL。
- [ ] **每月及迁移前**独立演练恢复，核对完整性、表、版本及行数，记录脱敏结果和可接受的数据恢复时间点。
- [ ] **切账号、清记忆或重置后**重新读取目标范围，确认旧请求不会回写。故障处理后复核配置覆盖、健康和新决策，再决定是否恢复正式模式。

## 18. 独立审计整改对照（S01–S18）

| 编号 | 整改要点 | 文档位置 |
|---|---|---|
| S01 | 关闭/不可用时记忆失效不复活、不误建库，待执行失效落盘并在恢复后重放 | 2、8.4 |
| S02 | 账号/角色/会话/目标四级隔离与代次；删除关系后版本高水位不复用；v1→v2 逐步迁移与拒绝未来版本 | 7、10 |
| S03 | 关闭、角色/关系重置、角色切换、灰度变更中止飞行中回复；无关重置与存储故障不影响正常投递 | 7、9 |
| S04 | 贡献明细回滚局部心境、清空正式/影子表达历史，兼容旧事件清零 | 8.4 |
| S05 | 专用执行器与只读事务约束使事件循环不被 SQLite 锁阻塞；无关策略更新不重写角色 | 5、12 |
| S06 | `schema_report` 全量校验、`tick_once()` 不虚假恢复、损坏库原样保留且不拖垮备份 | 10、12 |
| S07 | AGY 会话连续性：动态状态不进 `memory_session_key`/`persona_hash`，只进 `RequestKey.soma_fingerprint` | 8.5 |
| S08 | 影子模式 `would_*` 候选、`_shadow_history` 独立、实际注入 0、外部行为与关闭逐字节一致 | 8.2 |
| S09 | `soma_rollout` 小范围灰度、回退模式、允许列表优先级与飞行中代次失效 | 2、9 |
| S10 | 管理台关系列表按当前时间只读衰减显示，零写库且时钟回拨下结果确定 | 6、9 |
| S11 | `interaction_count` 与 `scored_count` 分离，冷却/日上限幂等 | 6 |
| S12 | 重排日计划 `nonce` 跨午夜、重启、夏令时保持；无关策略补丁不改角色版本 | 4、5 |
| S13 | 九类场景的部分投递记账，贴纸成功绝不记入核心投递 | 8.3 |
| S14 | 分批清理保护未完成输入与持久关系，健康计数与实际行数一致 | 10、12 |
| S15 | 单条消息、多证据事实、空来源与转发/引用/玩笑分类的统一联动 | 6、8.4 |
| S16 | 六阶段关系曲线、综合分阻尼、递减增益与禁止强迫措辞 | 6 |
| S17 | 五档表达优先级、`EXPRESSION_FACTORS` 白名单与指纹/文案重复抑制 | 8.1 |
| S18 | 十种健康状态完整可观测、仅 `verify_health()` 恢复与全链路非阻塞执行 | 11、12 |
