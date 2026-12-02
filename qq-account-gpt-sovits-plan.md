# 用个人 QQ 号发送 GPT-SoVITS 语音回复（TIM 日常使用）

适用环境为 Windows 笔记本、RTX 4050 Laptop（6 GB 显存）和你在 TIM 使用的普通 QQ 账号。第一版从一个指定私聊开始。对方发送指令，Gemini 或 OpenAI GPT 生成简短文字，再按当前登录 QQ 号的语音开关回复。**语音关只发文字，语音开只发语音条。** 两种模式都由登录的普通 QQ 号发送。

## 0. 软件和准备清单

| 什么时候用 | 软件或服务 | 提前准备什么 |
| --- | --- | --- |
| 测 QQ 收发 | **TIM、LLBot Desktop、NTQQ 插件、OneBot 11 插件** | 保留现用 TIM。若采用 LLBot 的 Windows 有头模式，另装官方 **64 位 QQ（NTQQ）**供 LLBot 启动。用一个你能扫码登录的普通 QQ 号，再准备另一个测试账号或请一位知情好友发私聊。先记下两个号码，区分发送端账号和允许触发回复的账号。[LLBot 安装说明](https://luckylillia.com/guide/choice_install) · [NTQQ 插件](https://github.com/LuckyLilliaDev/lucky-lillia-plugin-ntqq-protocol) · [OneBot 11 插件](https://github.com/LuckyLilliaDev/lucky-lillia-plugin-onebot11) |
| 测固定文字回复 | **Python 3 和本地桥接程序** | 准备一个有写入权限的项目目录，单独创建桥接程序的 Python 环境。桥接程序是后续要写的部分，负责收发、账号语音开关和模型调用。为 LLBot 的本机 OneBot 端口设置一个访问令牌。固定回复 **pong** 可以先验证 QQ 链路。[Python Windows 下载](https://www.python.org/downloads/windows/) · [LLBot 连接配置](https://luckylillia.com/guide/config) |
| 接入 AI 文字回复 | **Gemini API 或 OpenAI API** | 选一家，准备一把有效的 API Key 和可用的模型额度。已有的 Gemini Key 可先做一次短文本请求。若打算用 Google AI Pro 赠金抵扣，确认赠金应用到了该 API 项目所用的结算账号。密钥留在本机配置中。[Gemini API Key](https://aistudio.google.com/docs/api-key) · [OpenAI API 快速入门](https://developers.openai.com/api/docs/quickstart) · [Google 开发者赠金规则](https://developers.google.com/profile/help/benefits?hl=en) |
| 测本地语音 | **NVIDIA 驱动、GPT-SoVITS Windows CUDA 整合包、V5 Turbo 预训练权重** | 若 4050 的驱动正常，先沿用现有驱动。确认整合包支持 V5 Turbo，缺少的模型和中文前端文件按对应版本说明补齐。准备一小段干净的单人 WAV（可先取约 5–10 秒）及其逐字稿，使用自己的声音或已获授权的声音。给下载、解压和缓存留出磁盘空间。[NVIDIA 驱动](https://www.nvidia.com/en-us/drivers/) · [GPT-SoVITS Windows 安装](https://github.com/bilibili/GPT-SoVITS#windows) · [V5 权重](https://huggingface.co/lj1995/GPT-SoVITS/tree/main/gsv-v5-pretrained) |
| 测 QQ 语音条 | **可播放 WAV 的播放器，必要时准备 FFmpeg** | 先备一条能在本机播放的短 WAV。若 LLBot 日志提示缺少 FFmpeg 或编码转换失败，再按项目文档配置 FFmpeg。[LLBot 配置](https://luckylillia.com/guide/config) |

安装和验证可以按 **LLBot 同号在线 → 固定文字回复 → Gemini 或 GPT 文字回复 → 本地生成 WAV → 发送语音条 → 测试账号开关** 的顺序进行。只测试文字模式时，准备到第三步即可。如果选择只装 TIM 的方案，先按下一节验证独立登录模式，再继续后面的收发测试。

## 1. 总体接法

TIM 负责你日常看消息和手动聊天。腾讯的 TIM 官网说明，它使用 QQ 账号登录，好友和消息可以同步。自动回复端单独连接普通 QQ 账号。LLBot 的 Windows 有头模式文档要求 **官方 64 位 NTQQ**，我在 LLBot 文档里没有找到直接挂载 TIM 的支持说明，也没有实测 TIM 和 LLBot 同号并行登录。[腾讯 TIM 官网](https://tim.qq.com/) · [LLBot Windows 安装说明](https://luckylillia.com/guide/choice_install) · [LLBot NTQQ 插件](https://github.com/LuckyLilliaDev/lucky-lillia-plugin-ntqq-protocol)

| 你希望的使用方式 | 接法 |
| --- | --- |
| 日常继续用 TIM，接受后台装一个 QQ 客户端 | 先试 LLBot 有头模式，由它启动官方 NTQQ。桥接程序通过 OneBot 收发。先验收同号在线和 TIM 同步，再接 AI。 |
| Windows 上只装 TIM，接受另有独立登录会话 | 可以评估 LLBot 文档中的无头模式。它独立登录账号，需要先验证当前安装版本、登录条件和 OneBot 收发。 |
| 只让当前 TIM 登录会话自动收发 | 目前缺少已验证的 TIM 接入，暂时可用 GPT-SoVITS 生成文件后在 TIM 手动发音频。自动发语音条需先找到明确支持 TIM 的协议端。 |

[LLBot 登录与无头模式说明](https://luckylillia.com/guide/choice_install) · [LLBot 配置说明](https://luckylillia.com/guide/config)

~~~text
指定好友发「/ask 用两句话介绍熊猫」
  → LLBot 通过独立登录的普通 QQ 号接收消息
  → OneBot 11 正向 WebSocket 把事件交给本地桥接程序
  → 桥接程序请求 Gemini 或 OpenAI GPT，取得文字
  → 桥接程序读取当前登录 QQ 号的回复模式
      文字 → OneBot 11 发送 text 消息
      语音 → GPT-SoVITS /tts 用 RTX 4050 合成 WAV → OneBot 11 发送 record 语音条
  → 指定好友在原私聊收到一种形式的回复
  → 你在 TIM 的同一会话里检查同步，语音模式下还可检查播放
~~~

| 组件 | 作用 | 运行位置 |
| --- | --- | --- |
| LLBot Desktop 和 NTQQ 插件 | 登录个人 QQ 号，收发 QQ 消息 | 本机 |
| LLBot 的 OneBot 11 插件 | 向桥接程序提供消息事件和发送接口 | 本机 |
| 桥接程序 | 匹配指令、按登录账号读取回复模式、调用模型并回复原会话 | 本机 |
| Gemini API 或 OpenAI API | 生成要念的文字。建议第一版先接 Gemini | 云端 |
| GPT-SoVITS V5 Turbo | 用选定的参考录音合成语音 | 本机 GPU |

这个方案在 OneBot 11 接口上参考 **qq-bridge**，用 LLBot 提供 QQ 连接，用小桥接程序串联消息、对话和语音。原项目依赖的 SnowLuma 已停止公开提供运行时。[qq-bridge 归档说明](https://github.com/Derpyu520/qq-bridge/issues/180)

### qq-bridge 的收发代码怎么参考

| 要做的功能 | 参考源码 | 本方案的接法 |
| --- | --- | --- |
| 接收私聊和群聊 | **bridge.js** 注册私聊和群聊回调，统一比较发送者与登录账号，过滤自己发出的消息。[入站回调](https://github.com/Derpyu520/qq-bridge/blob/main/src/bridge.js#L12417) | 由自己的 WebSocket 客户端接收 LLBot 的 OneBot 事件。统一 ID 类型，区分 **private** 和 **group**，先过滤自身消息和未授权会话。 |
| 发送文字 | **onebotSend** 根据会话选 **send_private_msg** 或 **send_group_msg**，构造文字消息段，再检查返回状态。[文字发送](https://github.com/Derpyu520/qq-bridge/blob/main/src/bridge.js#L7901) | 私聊用原事件 **user_id**，群聊用 **group_id**。首版用同一条 WebSocket 收事件和发 action，按 **echo** 匹配回执。原项目的文字发送走 HTTP。 |
| 发送与核对语音 | **sendVoiceV2** 把受控目录的音频封成 **record** 消息段并按会话排队。发送后可按消息 ID 回读确认消息类型。[语音发送](https://github.com/Derpyu520/qq-bridge/blob/main/src/bridge.js#L1732) · [语音回读](https://github.com/Derpyu520/qq-bridge/blob/main/src/bridge.js#L1863) | 把本机 TTS 生成的文件交给 LLBot。先验收它接受的文件路径与编码，网关回执配合接收端播放确认。 |
| 连接与账号校验 | **snowluma-conn.js** 自动查找 SnowLuma 的账号配置，探测该账号的 HTTP 和 WebSocket 凭据。[连接模块](https://github.com/Derpyu520/qq-bridge/blob/main/src/snowluma-conn.js) | 使用显式配置的 LLBot 地址和令牌。每次建连后用 **get_login_info** 核对是不是指定账号。SnowLuma 目录发现、令牌扫描和 SDK 回调属于它自己的实现。 |

实现时优先根据 OneBot 11 规范自行写一个薄适配器，沿用上表的收发结构和检查顺序。如果直接复制源码，按所用版本核对许可。项目声明 **main** 使用 **PolyForm Noncommercial 1.0.0**，**v0.2.1-r1** 及更早已发布版本沿用各自发布时的 MIT 许可。旧版是否包含所需的语音代码，需要按对应 tag 检查。[项目许可说明](https://github.com/Derpyu520/qq-bridge#使用边界与许可) · [OneBot 11 规范](https://github.com/botuniverse/onebot-11)

## 2. 第一阶段 · 验证 TIM 与自动回复端可以一起用

1. 从 LLBot 项目发布页下载 Windows x64 Desktop 包。按安装文档准备 64 位官方原版 NTQQ，用 LLBot 启动并按提示登录你控制的 QQ 号。对初次测试，建议用你控制的测试号和知情的好友。非官方接入可能受 QQ 客户端兼容性和账号限制影响。[LLBot 安装说明](https://luckylillia.com/guide/choice_install) · [LLBot 发布页](https://github.com/LuckyLilliaDev/LuckyLilliaBot/releases) · [非官方 QQ 接入说明](https://github.com/Derpyu520/qq-bridge#使用边界与许可)
2. 如果装的是 **LLBot 9.x**，在插件市场分别安装并启用 **NTQQ** 和 **OneBot 11**，再进入各自配置页。旧教程的「Bot 配置」可用来理解概念，实际入口以你装的版本为准。[NTQQ 插件](https://github.com/LuckyLilliaDev/lucky-lillia-plugin-ntqq-protocol) · [OneBot 11 插件](https://github.com/LuckyLilliaDev/lucky-lillia-plugin-onebot11)
3. 启用 **OneBot 11 正向 WebSocket**。本机测试地址可用 **ws://127.0.0.1:3001**，按界面实际设置填写端口和路径。将监听限制在本机，设置独立访问令牌。客户端握手使用 **Authorization: Bearer <令牌>**。消息格式选数组，关闭自身消息和离线历史上报（如当前版本提供这些选项）。[LLBot 配置说明](https://luckylillia.com/guide/config)
4. 先用 **get_login_info** 确认 LLBot 登录的是预期测试号。将该账号设为文字模式后，让测试好友从另一个账号发 **/ping**，用 **send_private_msg** 发回 **pong**。检查对方看到的发送者是测试号，同时在 TIM 的同一会话检查来信和已发回复是否同步。记录 TIM、LLBot、NTQQ 插件、OneBot 11 插件与 QQ 客户端版本，便于升级后复测。[OneBot 11 API](https://github.com/botuniverse/onebot-11/blob/master/api/public.md) · [LLBot API 文档](https://api.luckylillia.com/doc-7202281)

**验收**　TIM 和自动回复端使用同一个测试号时都能保持登录，新的测试来信被处理一次，两边都能观察到预期消息。再从 TIM 手动发一条消息，确认它不会触发自动回复。如果发生顶号或同步异常，先单独验证 LLBot 收发，再确认能否同时使用 TIM。同号共存失败会影响这套日常使用方式，应在接 Gemini 前确认。

## 3. 第二阶段 · 在 4050 上生成一条可播放的 WAV

1. 按 GPT-SoVITS 上游文档安装 Windows CUDA 版和 V5 预训练权重。先在 WebUI 选择 **V5 Turbo**，加载自己的录音或已获授权的干净录音，并填入对应的逐字文本。先用一句短中文验证音色和发音。[Windows 安装](https://github.com/bilibili/GPT-SoVITS#windows) · [V5 权重与版本说明](https://github.com/bilibili/GPT-SoVITS#v5-release-notes)
2. 用同一套 Python 环境启动 **api_v2.py**。推理配置须实际选中 V5 Turbo 权重，并启用 CUDA 与半精度。检查启动日志里的设备和模型路径，避免误用配置里的其他模型或 CPU。显存测试从批大小 1 和短句开始，先只保留一套推理进程。6 GB 上的峰值需要实测。[推理配置源码](https://github.com/bilibili/GPT-SoVITS/blob/main/GPT_SoVITS/TTS_infer_pack/TTS.py) · [API 源码](https://github.com/bilibili/GPT-SoVITS/blob/main/api_v2.py)

上游示例 YAML 的 **custom** 段选的是 V2。复制一份为 **tts_infer_v5turbo.yaml**，在 **custom** 段保留 BERT 和 HuBERT 的现有路径，确认以下字段。GPT-SoVITS 会从 V5 权重目录加载相应声码器。[上游示例配置](https://raw.githubusercontent.com/bilibili/GPT-SoVITS/main/GPT_SoVITS/configs/tts_infer.yaml) · [V5 权重目录](https://huggingface.co/lj1995/GPT-SoVITS/tree/main/gsv-v5-pretrained)

~~~yaml
# 合并进现有的 custom 段，保留该段的其他字段。
custom:
  device: cuda
  is_half: true
  version: v5turbo
  t2s_weights_path: GPT_SoVITS/pretrained_models/s1v3.ckpt
  vits_weights_path: GPT_SoVITS/pretrained_models/gsv-v5-pretrained/s2Gv5turbo.pth
~~~

在 GPT-SoVITS 根目录、用它的运行环境执行。

~~~powershell
python api_v2.py -a 127.0.0.1 -p 9880 -c GPT_SoVITS/configs/tts_infer_v5turbo.yaml
~~~

下面是 **POST http://127.0.0.1:9880/tts** 的示例请求体。把音频绝对路径和参考文本换成自己的，示例里的 **sample_steps: 4** 用于 V5 Turbo。

~~~json
{
  "text": "你好，这是一条本地合成的测试语音。",
  "text_lang": "zh",
  "ref_audio_path": "D:/qq-voice/voices/reference.wav",
  "prompt_text": "把这一行替换为参考录音里实际说的话。",
  "prompt_lang": "zh",
  "text_split_method": "cut5",
  "batch_size": 1,
  "sample_steps": 4,
  "media_type": "wav",
  "streaming_mode": false
}
~~~

把上面的请求体以 UTF-8 保存为当前目录的 **tts-test.json**，运行下面的 PowerShell 命令保存音频。第三阶段需要使用这个 WAV 的实际绝对路径。

~~~powershell
$ttsBody = Get-Content -LiteralPath .\tts-test.json -Raw -Encoding UTF8
Invoke-WebRequest -Uri http://127.0.0.1:9880/tts -Method Post -ContentType 'application/json; charset=utf-8' -Body ([Text.Encoding]::UTF8.GetBytes($ttsBody)) -OutFile .\test.wav
~~~

用播放器打开 WAV。首测分别记下模型加载和实际合成时的任务管理器「专用 GPU 内存」以及整机内存。若出现 CUDA 显存不足，先确认只有一套推理进程、配置为半精度、批大小为 1，再试短句。短句仍失败就用 V2 先验证 QQ 语音链路。[GPT-SoVITS 请求与响应](https://github.com/bilibili/GPT-SoVITS/blob/main/api_v2.py#L1684) · [Turbo 的 4 步推理设置](https://github.com/RVC-Boss/GPT-SoVITS/blob/main/GPT_SoVITS/inference_webui_fast.py)

**验收**　一次请求返回能播放的 WAV，短句完整可听。记录第一次生成和随后重复生成的耗时。

## 4. 第三阶段 · 由个人 QQ 号发送语音条

先把刚生成的短 WAV 发到同一个测试私聊。用 OneBot 的 **record** 消息段，沿用已经跑通的 WebSocket 连接。下面是协议层单次手动测试，其中 QQ 号、路径和请求标识都是占位值。通过自动回复链路测试时，先为当前账号打开语音。

~~~json
{
  "action": "send_private_msg",
  "params": {
    "user_id": 123456789,
    "message": [
      {
        "type": "record",
        "data": {"file": "file:///D:/qq-voice/outbox/test.wav"}
      }
    ]
  },
  "echo": "voice-smoke-001"
}
~~~

- 最终目标是接收方看到可直接点开的 **QQ 语音条**。核对返回的 **echo** 和 **retcode**，同时让接收方确认实际可播放。
- 文件 URI 需对 **LLBot 进程**可读。先尝试同机的绝对路径和短 WAV。若当前插件需要转换或拒绝文件，查看 LLBot 日志和该版本文档，确认 FFmpeg 路径、允许的音频编码和传入方式，再用同一条短音频重测。OneBot 规范描述的是消息段，具体编解码能力要以安装版本实测为准。[OneBot 语音消息段](https://github.com/botuniverse/onebot-11/blob/master/message/segment.md#语音) · [LLBot 配置文档](https://luckylillia.com/guide/config)
- 每次生成用唯一文件名。收到明确发送结果后再清理。发送超时且结果不明时，把文件留给短期清理任务，在 QQ 中确认结果后决定是否手动补发，避免重复语音。

**验收**　已知 WAV、GPT-SoVITS 刚生成的 WAV 都能在指定私聊中播放。再打开自己 TIM 的同一会话，检查已发语音条是否同步、能否点开播放。

## 5. 第四阶段 · 接入 Gemini 或 OpenAI GPT

第一版用一个 Python 小程序就够了。WebSocket 的接收循环继续处理事件和 API 响应，独立工作队列串行跑模型调用和语音生成。这能避免一个语音任务堵住 OneBot 回执，也能避免多条请求同时抢 4050 的显存。

| 模块 | 职责 |
| --- | --- |
| onebot_client | 建连、读取事件、按 echo 匹配发送回执、断线后重连 |
| handlers | 解析消息段、过滤自身事件和未授权聊天、识别指令、去重、排队 |
| settings | 核对当前登录账号，按 QQ 号读取和保存回复模式 |
| llm_client | 接 Gemini 或 OpenAI，返回适合朗读的纯文本 |
| tts_client | 调用本机 /tts，检查语音响应并写入发送目录 |
| worker | 生成文本，按回复模式选择投递方式，记录耗时和失败阶段 |

首版定义三个命令，测试时能快速判断哪一步出错。

| 指令 | 行为 |
| --- | --- |
| **/ping** | 用当前模式回复固定内容 **pong**，检查 QQ 收发 |
| **/say 你好** | 直接用当前模式回复「你好」，检查投递链路 |
| **/ask 用两句话介绍熊猫** | 调用配置的聊天模型，用当前模式发送结果 |

建议先配置 **Gemini**，因为你前面考虑了 Google AI Pro 的开发者赠金。也可以把提供方切换到 **OpenAI**，用其 Responses API。模型名放在环境配置里，按账号能用的模型填写。两家 API Key 分开保存，只读取当前提供方的密钥。第一版可按单轮处理，提示模型用两三句自然中文、输出适合朗读的纯文本。建议将回复控制在约 100 个汉字，具体长度可按语音测试调整。[Gemini 文本生成](https://aistudio.google.com/docs/text-generation) · [OpenAI API 快速入门](https://developers.openai.com/api/docs/quickstart) · [Google 开发者赠金说明](https://developers.google.com/profile/help/benefits?hl=en)

建议保留的配置项如下。示例路径和地址按本机修改，密钥放在本地环境或被 Git 忽略的配置文件里。

| 配置 | 示例或含义 |
| --- | --- |
| **ONEBOT_WS_URL**、**ONEBOT_TOKEN** | 本机 WebSocket 地址和独立令牌 |
| **ALLOWED_PRIVATE_QQ** | 首次只填一个知情测试好友的 QQ 号 |
| **LLM_PROVIDER**、**LLM_MODEL** | 例如 gemini，以及对应模型 ID |
| **GEMINI_API_KEY** 或 **OPENAI_API_KEY** | 云端文字生成凭据 |
| **TTS_URL** | http://127.0.0.1:9880/tts |
| **TTS_REF_AUDIO**、**TTS_REF_TEXT** | 本机参考录音绝对路径和对应文本 |
| **OUTBOX_DIR** | 专用临时音频目录，发送路径由程序生成 |

### 每个登录 QQ 号单独控制语音开关

本地管理页显示 **当前登录 QQ 号**和一个**「语音回复」开关**。保存后立即生效，重启后仍按该账号的设置运行。管理页只监听本机，并要求管理凭据才能修改。QQ 联系人发送的指令只触发回复。TIM 里的手动聊天按你自己的操作发送。

| 开关 | 自动回复 | 合成失败时 |
| --- | --- | --- |
| 关（新账号默认） | 只发文字段，跳过 GPT-SoVITS。即使 TTS 服务没启动，文字回复也能正常工作。 | 无需调用 TTS。 |
| 开 | 先用 GPT-SoVITS 合成，再发一条语音。 | QQ 不发消息，本地管理页和日志显示失败原因。 |

设置以已登录的 QQ 号为键，本地保存。以下两个号码仅作示例。文字回复和语音回复都适用这个设置，包括测试指令，以及以后启用的群聊回复。

~~~json
{
  "account_modes": {
    "123456789": "voice",
    "987654321": "text"
  }
}
~~~

- **确认登录账号。** 建连时通过 **get_login_info** 取得登录 QQ 号，和预期账号核对后才启用自动回复。开关的保存请求应附带页面显示的账号，若保存时已切号，就提示刷新并重新选择。切号后读取新账号的设置，清掉旧连接的未发送任务。
- **保存设置。** 设置文件只允许 **text** 和 **voice**。本地写入临时文件再替换，成功后再更新内存中的模式。状态更新失败时，管理页保留原设置并给出错误。
- **规定切换何时生效。** 尚在队列里等待的任务按开始处理时的模式执行。已经开始但还没提交给 OneBot 的任务，如处理期间发生过切换，就取消并记在本地。投递前核对账号、连接和模式版本，把最终检查和提交放在同一个同步边界内。QQ 已接收的消息可能在切换后才显示。

## 6. 消息处理与失败时的行为

1. 接收后先检查账号、会话和指令。只从 **text** 消息段读取指令内容。回复目标从已通过检查的原事件取得，模型只返回要朗读的文本。
2. 以登录账号、会话和 OneBot **message_id** 去重，重连也使用同一去重记录。单机试跑可用有期限的内存记录，若要支持重启去重再存入 SQLite。
3. 语音模式下 TTS 逐条处理，队列设有限容量。可从允许 **1 条运行、2 条等待**开始。超过容量时在本地显示忙碌。文字模式下可在原会话发简短的文字忙碌提示。
4. 云端请求失败时，文字模式可发一次固定的文字错误提示。语音模式的合成、音频校验、模型请求或发送失败统一在本地记录，QQ 里保持静默。任何模式遇到发送超时且结果不明时，按第三阶段核对，避免重复消息。
5. 日志记录请求标识、阶段、耗时和结果即可。参考录音留在本机。云端模型收到当前触发的文字和相应提示词，QQ 收到发送的成品音频。对测试联系人说明语音由 AI 合成。

## 7. 验收顺序

| 测试 | 通过标准 |
| --- | --- |
| 关闭语音后，指定好友发 **/ping** | 原私聊收到一次文字回复，发件人是登录的个人 QQ |
| TIM 和自动回复端同时登录同一个测试号 | TIM 中能看到新来信与自动回复，手动发消息不会触发自动回复 |
| 其他好友发 **/ask 用两句话介绍熊猫**，或自己发送同样的文字 | 不调用云端或 TTS |
| 打开语音后，依次发送 **/ping**、**/say 你好** 和 **/ask 用两句话介绍熊猫** | 每条指令各收到一条可播放的语音，共三条，没有文字回复 |
| 关闭语音并停掉 GPT-SoVITS，再发送 **/ask 用两句话介绍熊猫** | 只收到模型的文字回复，TTS 调用为零 |
| 打开语音并停掉 GPT-SoVITS，再发送 **/ask 用两句话介绍熊猫** | QQ 无自动回复，本地能定位失败阶段 |
| 给测试号 A 打开语音、给测试号 B 关闭语音，再重启并切号 | A 和 B 各自恢复设置，A 的待发送任务不会用 B 发出 |
| 合成过程中关闭语音 | 待投递的旧任务取消，下一次请求只发文字 |
| 连发两条指令 | 按队列顺序回复，临时语音不串文件 |
| WebSocket 断线或发送结果不明 | 恢复连接后仍可处理新命令，旧请求不会盲目重发 |

私聊稳定后再加一个指定群。群里可要求同时 **@你的 QQ 号**和输入 **/ask**，然后按事件中的 **group_id** 用 **send_group_msg** 回复，回复类型沿用登录账号的设置。LLBot 和桥接需要保持运行，打开语音时还需要启动 GPT-SoVITS。电脑睡眠期间会暂停处理。[OneBot 11 群聊发送接口](https://github.com/botuniverse/onebot-11/blob/master/api/public.md)

本方案依据项目文档和 qq-bridge 源码整理。实施前先验证 **TIM 与自动回复端能否同号共存**，再测 **LLBot 能否把 WAV 发成语音条、TIM 是否同步这条语音**，以及 **4050 6 GB 跑 V5 Turbo 的峰值显存和耗时**。
