# Agent-Harness 工程架构与代码逻辑详细解析

> **源码来源**：`jeir@192.168.123.88:~/src/agent-harness`  
> **分析快照**：Git 分支 `jian/add-speak-to-robot`（Commit `676def4`）  
> **文档日期**：2026-12-10  

---

## 目录

1. [项目定位与核心业务线](#1-项目定位与核心业务线)
2. [顶层目录结构与现役/遗留模块甄别](#2-顶层目录结构与现役遗留模块甄别)
3. [多环境管理与进程编排体系（Pixi + Process Compose）](#3-多环境管理与进程编排体系pixi--process-compose)
4. [系统总体架构、端口矩阵与通信协议](#4-系统总体架构端口矩阵与通信协议)
5. [15 个现役模块代码逻辑详析](#5-15-个现役模块代码逻辑详析)
   - [5.1 核心底座层 (`hpr-core-*`)](#51-核心底座层-hpr-core-)
   - [5.2 Web 工作台、网关与录制重建层 (`hpr-bp-web*` & `hpr-bp-gateway`)](#52-web-工作台网关与录制重建层-hpr-bp-web--hpr-bp-gateway)
   - [5.3 Unitree G1 感知、操控、导航与语音层 (`hpr-g1-camera`, `hpr-bp-*`, `unitree-sdk2-python`)](#53-unitree-g1-感知操控导航与语音层-hpr-g1-camera-hpr-bp--unitree-sdk2-python)
   - [5.4 RoboDojo 仿真评测层 (`hpr-robodojo-*`)](#54-robodojo-仿真评测层-hpr-robodojo-)
6. [端到端运行链路拆解](#6-端到端运行链路拆解)
7. [核心工程设计与安全机制总结](#7-核心工程设计与安全机制总结)
8. [常用开发、部署与测试命令速查](#8-常用开发部署与测试命令速查)

---

## 1. 项目定位与核心业务线

`agent-harness`（Hyperplanex / HPR 机器人智能体框架）是一个基于 **MCP（Model Context Protocol, Streamable HTTP）** 构建的多进程具身智能工程 Monorepo。其核心理念是将 **外层决策大脑（LLM Agent）**、**人机交互与可观测性网关**、以及 **底层多模态感知/记忆/导航/运动控制** 彻底解耦，通过标准协议与明确的状态边界实现跨平台部署和故障隔离。

工程同时支持两大核心业务线：

1. **Backpack (`bp`) — Unitree G1 人形机器人实机栈（当前主线）**
   - 部署在 Jetson Thor（Linux ARM64）或 x86_64 Linux 主机上，经以太网连接 G1 本体 DDS 与 G1 PC2 机载相机服务。
   - 集成完整能力闭环：多模态视觉对话、Web 工作台与本地语音输入（STT）、流式语音合成并直推 G1 扬声器（TTS）、基于 Qdrant 的长时语义/地图地标记忆、dimOS 底盘导航与实时 Costmap 渲染、SAM3 目标分割 + Pinocchio/OMPL/cuRobo 机械臂运动规划与 `rt/arm_sdk` 实机控制，以及 Rerun 录制/离线回放/MuJoCo 场景自动重建。
2. **RoboDojo — 双臂仿真评测栈**
   - 对接 RoboDojo + XPolicyLab 仿真环境（双臂 `arx_x5`）。
   - 采用“外层 Harness 观察与门控 + 内层 Python VLM 策略高频闭环执行”的双层架构，无训练即可评测复杂桌面操作任务（如 `stack_bowls`）。

---

## 2. 顶层目录结构与现役/遗留模块甄别

### 2.1 顶层文件树

```text
~/src/agent-harness/
├── pixi.toml / pixi.lock        # Pixi 多环境依赖锁定与所有一键运行/测试任务
├── eval.toml                    # RoboDojo 桥接与评测客户端共享配置
├── .env / .env.example          # API Key、Harness 身份 UUID、G1 网卡、TeleImager/地图快照配置
├── README.md                    # 工程总览、环境要求与常用命令
├── ARCHITECTURE.md              # 系统架构设计与协议不变量说明
├── DESIGN.md / CODE_STYLE.md    # 视觉/文案规范（KIRANA/Poppins/配色）与多语言代码规范
├── AGENTS.md                    # 面向 AI 编程助手的仓库操作指南
├── prek.toml / ruff.toml        # Git Pre-commit 钩子与 Python/JS 格式化检查配置
├── .agents/skills/              # 工程内置 Agent Skill（如 reconstruct-g1-environment）
├── data/
│   ├── config/
│   │   ├── harness/*.toml       # Harness 连接各 MCP 服务与观测模式的预设配置
│   │   └── process-compose/     # 多进程组合编排 JSON 配置与 README
│   ├── memory/                  # Qdrant 本地记忆快照目录（每次启动生成 memory_<UTC>）
│   ├── camera/                  # 相机录制与测试数据（含 .rrd 示例）
│   ├── design/                  # 品牌字体与配色资产
│   └── examples/                # 操控示例图片（如 door-open-panel.jpg）
├── modules/                     # 核心代码模块（注意甄别 15 个现役 vs 11 个遗留目录）
├── scripts/                     # quality.py（代码质量检查）、run_module_tests.py
└── tests/                       # 顶层跨模块集成测试（MCP、桥接生命周期、CLI、RGB-D 等）
```

### 2.2 现役模块 vs 遗留未追踪目录（重要）

通过 `git ls-files modules/` 核实，`modules/` 下目前包含 **15 个 Git 追踪的现役核心模块** 和 **11 个未追踪的历史遗留目录**（重构更名时残留在磁盘上的旧目录）：

- **15 个现役核心模块（Git 追踪，实际参与运行与构建）**：
  - 核心底座：`hpr-core-harness`、`hpr-core-memory`、`hpr-core-bridge-protocol`
  - Web 与网关：`hpr-bp-web`、`hpr-bp-web-server`、`hpr-bp-gateway`
  - G1 实机栈：`hpr-g1-camera`、`hpr-bp-g1-bridge`、`hpr-bp-g1`、`hpr-bp-dimos-navigation`、`hpr-bp-speech`、`hpr-bp-stt`、`unitree-sdk2-python`
  - RoboDojo 仿真栈：`hpr-robodojo-bridge`、`hpr-robodojo-llm-policy`
- **11 个历史遗留目录（未追踪，阅读代码时请直接忽略）**：
  - `g1_manipulation`、`hpr-api-gateway`、`hpr-g1-manipulation`、`hpr-harness`、`hpr-manipulation`、`hpr-memory`、`hpr-robot-protocol`、`hpr-speech`、`hpr-unitree-bridge`、`hpr-unitree-robot`、`hpr-unitree-sdk2-python`
  - 对应关系示例：`hpr-harness` → `hpr-core-harness`、`hpr-memory` → `hpr-core-memory`、`hpr-api-gateway` → `hpr-bp-gateway`、`hpr-robot-protocol` → `hpr-core-bridge-protocol`、`hpr-unitree-bridge` → `hpr-bp-g1-bridge`、`hpr-g1-manipulation` → `hpr-bp-g1`、`hpr-speech` → `hpr-bp-speech`。

---

## 3. 多环境管理与进程编排体系（Pixi + Process Compose）

### 3.1 三套隔离的 Pixi 运行环境 (`pixi.toml`)

仓库使用 Pixi（`>=0.82.0`，开启 `pixi-build` 预览特性）统一管理跨平台原生库、Python 与 Node.js 依赖，划分为 3 个互不冲突的环境：

| Pixi 环境 | Python 版本 | 目标平台 | 核心依赖栈 | 承担组件 |
| :--- | :--- | :--- | :--- | :--- |
| **`backpack`** | `3.12.*` | `linux-64` (glibc 2.35)<br>`linux-aarch64` (glibc 2.35)<br>`win-64` | Node.js 22、Caddy 2.11+、Process Compose、CycloneDDS 0.10.5（Git 源码构建）、`unitree-sdk2py`、`dimos[web]==0.0.15`、PyTorch 2.11、vLLM 0.26、Pinocchio 4.1、CasADi、OMPL 2.0、Qdrant/Transformers、`transcribe-cpp`、Rerun 0.45；**ARM64 Thor 额外编译安装 `nvidia-curobo v0.9.0` (CUDA 13.2)** | Harness、Gateway、WebServer、Memory、G1 Bridge、G1 Manipulation、Speech/TTS、STT、dimOS Check |
| **`g1`** | `3.10.*` | `g1-linux-64` (glibc 2.31)<br>`g1-pc2` (aarch64, glibc 2.31)<br>`win-64` | `pyrealsense2==2.58.3` (cpu/RSUSB)、NumPy 1.26.4、CycloneDDS 0.10.5、`unitree-sdk2py`、`teleimager[server]` | 独立运行在 G1 PC2 上的 `hpr-g1-camera` 采集服务 |
| **`robodojo`** | `3.11.*` | `linux-64` / `linux-aarch64` / `win-64` | Node.js 22、Process Compose、`mcp==1.30.0`、`anthropic==2.3.0`、Transformers、OpenCV Contrib、PyZMQ | RoboDojo Bridge、LLM Policy Server、离线 MCP 集成测试 |

### 3.2 Process Compose 叠加编排机制 (`data/config/process-compose/`)

所有复合工作流均由 `pixi run compose <profile> [action] [mode]` 触发，底层按固定顺序叠加 JSON 配置文件（后加载的配置覆盖或扩展前序进程定义），关闭时按依赖逆序优雅终止（`--ordered-shutdown`）：

| 启动命令 | 叠加的配置文件 | 拉起的进程集合 | 适用场景 |
| :--- | :--- | :--- | :--- |
| `pixi run compose dev` | `base.json` + `dev.json` + `linux/windows.json` | `camera_mock`, `map_mock`, `memory`, `gateway`, `webserver`, `harness` | 无真机本地开发与 UI/对话/地图联调 |
| `pixi run compose bp` | `base.json` + `g1-bridge.json` + `speech.json` + `stt.json`(Linux) + `bp.json` + `linux.json` | `memory`, `gateway`, `webserver`, `g1_bridge`, `g1_capabilities_live`, `dimos_check`, `tts`, `speech`, `stt`, `harness` | 完整 Unitree G1 实机运行栈 |
| `pixi run compose bp --rerun` / `dev --rerun` | 在上述基础上叠加 `rerun-camera.json` | 额外拉起本地 Rerun Viewer | 实时查看 RGB/Depth、3D 姿态与 Costmap |
| `pixi run compose bp record` | `g1-bridge.json` + `bp-record.json` | `g1_bridge`, `record_rgbd` | 采集单次头戴相机 RGB-D 快照 |
| `pixi run compose dev replay` | `rerun-replay.json` | 只读回放模式 `gateway` + Rerun Viewer + `webserver` | 浏览器与 Rerun 同步回放历史 `.rrd` 录制 |
| `pixi run compose dev press-button [--sim]` | `press-button-mock.json` (+ `press-button-sim.json`) | `g1_capabilities_mock`, `press_button` | 离线/MuJoCo 仿真测试“按按钮”规划链 |
| `pixi run compose bp press-button --dry\|--sim\|--execute` | `g1-bridge.json` + `g1-capabilities-live.json` + `press-button-live/execute.json` | `g1_bridge`, `g1_capabilities_live`, `press_button` / `gateway` | 真机按按钮预览、仿真或人工确认执行 |
| `pixi run compose robodojo` | `base.json` + `robodojo.json` + `linux/windows.json` | `dev` 基础服务 + `bridge`(XPolicyLab) + `eval`(RoboDojo) | RoboDojo 双臂仿真评测 |

### 3.3 Harness 配置预设 (`data/config/harness/*.toml`)

Harness 通过 `--config <file>.toml` 决定观测机制（`[observation].type`）及挂载的 MCP 服务列表（`[[servers]]`）：

- **`bp.toml`（实机全功能）**：`observation.type = "mcp", server = "g1_bridge"`，同时挂载 6 个 MCP 服务：
  1. `dimos` (`:9990/mcp`) — 导航与地图状态工具
  2. `dimos_check` (`:9994/mcp`) — `wait_for_navigation_arrived`
  3. `g1_bridge` (`:8001/mcp`) — `observe`
  4. `g1_manipulation` (`:9991/mcp`) — `observe`, `segment_objects`, `localize_target`, `plan_motion`, `action_wave`, `control_gripper`
  5. `speech` (`:9992/mcp`) — `say`
  6. `memory` (`:9993/mcp`) — 7 个 CRUD 与检索工具
- **`dev.toml`**：`observation.type = "none"`，仅连接 `memory` (`:9993/mcp`)。
- **`robodojo.toml`**：`observation.type = "robodojo"`，连接 `:8001/mcp`，暴露内置封装工具 `run_llm_policy`。
- **`g1_bridge.toml` / `dimos.toml` / `g1_capabilities.toml` / `speech.toml` / `default.toml`**：各单服务调试或专项测试预设。

---

## 4. 系统总体架构、端口矩阵与通信协议

### 4.1 架构拓扑图

```mermaid
flowchart TB
    subgraph UI["用户交互层"]
        Browser["Web 工作台<br/>(hpr-bp-web)"]
        TUI["终端交互界面<br/>(Pi TUI / Plain CLI)"]
        Rerun["Rerun Viewer<br/>(3D / RGB-D / Costmap)"]
    end

    subgraph Edge["边缘代理与网关层"]
        Caddy["Caddy HTTPS 代理<br/>:8443 (hpr-bp-web-server)"]
        STT["Handy STT Worker<br/>WS :18092 (hpr-bp-stt)"]
        GW["Litestar Gateway<br/>HTTP :8002 (hpr-bp-gateway)"]
    end

    subgraph Core["智能体决策核心"]
        Harness["hpr-core-harness<br/>Node.js Pi Agent + 快照服务 :8003"]
        LLM["外部视觉大模型<br/>(ZenMux / OpenRouter / DeepSeek)"]
    end

    subgraph MCP["本地 MCP 微服务总线 (127.0.0.1 Streamable HTTP /mcp)"]
        Bridge["g1_bridge :8001<br/>RGB-D观测 + Costmap<br/>(hpr-bp-g1-bridge)"]
        Manip["g1_manipulation :9991<br/>SAM3 + 运动规划 + DDS执行<br/>(hpr-bp-g1)"]
        Dimos["dimOS :9990<br/>外部导航栈"]
        NavCheck["dimos_check :9994<br/>到达轮询封装<br/>(hpr-bp-dimos-navigation)"]
        Speech["speech :9992<br/>语音工具 MCP<br/>(hpr-bp-speech)"]
        Mem["memory :9993<br/>Qdrant 语义/地标记忆<br/>(hpr-core-memory)"]
    end

    subgraph Hardware["底层 Worker 与机器人硬件"]
        TTS["Qwen3-TTS Worker<br/>HTTP :18091 (vLLM GPU)"]
        Cam["G1 PC2 机载相机<br/>TeleImager ZMQ :55555-55557 / :60000<br/>(hpr-g1-camera)"]
        G1DDS["Unitree G1 本体 DDS<br/>rt/lowstate, rt/arm_sdk, AudioClient"]
        Zenoh["Zenoh 总线<br/>costmap + MapIdentityProvider"]
    end

    Browser -- "HTTPS :8443" --> Caddy
    Caddy -- "/v1/audio -> /stream" --> STT
    Caddy -- "/v1/*" --> GW
    TUI <--> Harness
    GW <--> Rerun
    GW <-- "双向镜像/快照恢复 :8003" --> Harness
    GW -- "直连 ZMQ GET_DATA/MJPEG" --> Cam
    GW -- "直连 /v1/memories" --> Mem
    GW -- "直连 /maps/costmap/latest" --> Bridge
    Harness <--> LLM

    Harness -- "MCP /mcp" --> Bridge
    Harness -- "MCP /mcp" --> Manip
    Harness -- "MCP /mcp" --> Dimos
    Harness -- "MCP /mcp" --> NavCheck
    Harness -- "MCP /mcp" --> Speech
    Harness -- "MCP /mcp" --> Mem

    NavCheck -- "轮询 map_navigation_status" --> Dimos
    Bridge -- "订阅 RGB/Depth ZMQ" --> Cam
    Bridge <--> Zenoh
    Mem -- "查询 current map_id" --> Zenoh
    Manip -- "拉取 robot://cameras/cam_head/rgbd" --> Bridge
    Manip <--> G1DDS
    Speech -- "流式合成" --> TTS
    Speech -- "16kHz PCM AudioClient" --> G1DDS
```

### 4.2 全系统端口与通信协议速查表

| 端口 | 绑定地址 | 协议 | 所属进程 / 模块 | 用途 |
| :--- | :--- | :--- | :--- | :--- |
| **`8443`** | `0.0.0.0` (live)<br>`127.0.0.1` (replay) | HTTPS / WSS | `webserver` (`hpr-bp-web-server`) | 静态前端、API 反向代理、`/v1/audio` WebSocket 代理 |
| **`8001`** | `127.0.0.1` | Streamable HTTP (`/mcp`) + REST | `g1_bridge` 或 `robodojo-bridge` | 机器人状态/观测桥接、`/status` 探活、`/maps/costmap/latest` |
| **`8002`** | `127.0.0.1` | HTTP (Litestar) | `gateway` (`hpr-bp-gateway`) | Web API、MJPEG/Depth 转发、对话镜像、问题代理、记忆目录 |
| **`8003`** | `127.0.0.1` | HTTP | `harness` (`hpr-core-harness`) | Harness 对外暴露的会话快照、工具/技能目录、消息提交与问题回复端点 |
| **`9990`** | `127.0.0.1` | Streamable HTTP (`/mcp`) | 外部 `dimos` 栈 | dimOS 导航、地图观测与底盘控制工具 |
| **`9991`** | `127.0.0.1` | Streamable HTTP (`/mcp`) + REST | `g1_capabilities_live` (`hpr-bp-g1`) | G1 视觉分割、目标定位、运动规划、挥手、夹爪及实机执行/恢复接口 |
| **`9992`** | `127.0.0.1` | Streamable HTTP (`/mcp`) | `speech` (`hpr-bp-speech`) | `say` 语音播报 MCP 服务（`g1_capabilities` 独立启动默认也用 9992，Compose 中操控显式指定 9991 以避让） |
| **`9993`** | `127.0.0.1` | Streamable HTTP (`/mcp`) + `/health` | `memory` (`hpr-core-memory`) | Qdrant 本地语义记忆与地标记忆服务 |
| **`9994`** | `127.0.0.1` | Streamable HTTP (`/mcp`) | `dimos_check` (`hpr-bp-dimos-navigation`) | 导航到达有界轮询工具 `wait_for_navigation_arrived` |
| **`18091`** | `127.0.0.1` | HTTP | `tts` (`qwen_stream.py --serve`) | 常驻 Qwen3-TTS GPU 流式合成 Worker |
| **`18092`** | `127.0.0.1` | WebSocket (`/stream`) + `/ready` | `stt` (`handy_stream.py`) | 浏览器语音实时识别 Worker（Silero VAD + Nemotron ASR） |
| **`55555–55557`** | G1 PC2 (`192.168.123.164`) | ZMQ PUB/SUB | `hpr-g1-camera` (`teleimager-server`) | 头部、左手腕、右手腕 RGB JPEG 图像发布端口 |
| **`60000`** | G1 PC2 (`192.168.123.164`) | ZMQ REQ/REP | `hpr-g1-camera` (`GET_DATA`) | 相机配置、深度端口与内参发现服务（`dev` 模式下 mock 在 `127.0.0.1:16000`） |
| **`8000`** | `localhost` | WebSocket | RoboDojo / XPolicyLab | RoboDojo 仿真器与策略服务间的观测/动作通信端口（见 `eval.toml`） |

---

## 5. 15 个现役模块代码逻辑详析

### 5.1 核心底座层 (`hpr-core-*`)

#### 1) `modules/hpr-core-harness`（TypeScript / Node.js 22）

基于 `@earendil-works/pi-agent-core`、`pi-coding-agent`、`pi-mcp`、`pi-tui`、`pi-ai`（版本 `1.8.0`）构建的单进程智能体核心。

**关键源码职责映射**：

| 文件 | 核心类 / 函数 | 详细逻辑 |
| :--- | :--- | :--- |
| `src/cli.ts` | `main()` | 解析 CLI 参数（`--config`, `--mcp-endpoint`, `--plain`, `--provider`, `--model`）；非 TTY 或指定 `--plain` 时进入行式对话，否则进入 Pi `InteractiveMode` 富终端界面。 |
| `src/config.ts` | `harnessConfig()`, `loadEnvironment()` | 加载根目录 `.env`（环境变量优先）；用 TypeBox 校验 TOML/JSON 机器人配置；默认参数为输出预算 `16,000` tokens、请求超时 `300s`、默认 Provider 为 OpenRouter（`.env.example` 中常用 `zenmux` + `deepseek/deepseek-v4.1-flash`）。 |
| `src/agent.ts` | `createAgent()`, `latestImagesOnly()`, `harnessProvider()` | 创建持久化 `Agent` 实例；定义 **`latestImagesOnly`** 上下文过滤器：扫描消息历史，仅保留最后一条含图像消息（最新观测或最新图像工具结果）的图片数据，其余历史图片替换为文本占位标记，确保多轮交互不爆显存/token。 |
| `src/zenmux-provider.ts` | `zenmuxProvider()` | 启动时从 ZenMux 目录 API 拉取模型元信息并注册到 Pi `ModelRuntime`，采用 Chat Completions 接口并在多轮工具调用间透传签名推理信息（reasoning details）。 |
| `src/runtime.ts` | `RobotSession`, `createRobotRuntime()` | **核心装配器**：<br>1. 禁用 Pi 默认内置 MCP/全局扩展/全局技能（`disabledBuiltinExtensions: ['mcp']`, `noExtensions: true`），只显式加载 `robot`、`ask-user-question`、`gateway` 三个内置扩展及 `skills/` 目录。<br>2. `RobotSession` 覆写 `prompt()` 与 `isStreaming`/`isIdle`，将“拉取前置观测”纳入 Pi 繁忙态和取消生命周期。<br>3. 通过 `turn_start`/`tool_execution_end`/`tool_call` 事件钩子实现 **批次失败熔断**：同一轮中只要有一个工具失败，后续排队工具立即被拦截，防止在异常状态下继续动作。 |
| `src/mcp-extension.ts` | `McpExtension` | 用于 `mcp`、`dimos` 及多服务模式：<br>1. 为每个配置项维护独立 `pi-mcp` Streamable HTTP 客户端。<br>2. 工具命名空间化为 `<server_id>__<tool_name>`（超 64 字符或含非法字符时按 `(server_id, remote_name)` 做确定性哈希归一），并检验命名冲突。<br>3. 若配置了 `observation.server`，每轮用户消息前自动调用其 `observe()`，要求至少返回一张图像（兼容标准 MCP `ImageContent` 与 dimOS 内联 `image_url`）。<br>4. 单个辅助服务断线只撤回该服务工具，不影响其他可用服务。 |
| `src/robot-extension.ts` & `src/robot-mcp-client.ts` | `RobotExtension`, `RobotMcpClient` | 专用于 `unitree` 与 `robodojo` 本地桥接模式：<br>1. 会话启动后每秒轮询轻量级 `robot://status`，故障时按指数退避（2s → 30s）重连；单消息传输上限放宽至 **128 MiB** 以支持三路无损 4K RGB。<br>2. RoboDojo 模式下仅向模型暴露无参封装工具 `run_llm_policy`，内部基于 `session_id` + Pi 工具调用 ID 生成确定性 `request_id`，调用 `start_policy` / `get_run` / `cancel_run` 实现丢包对账而非盲目重放。<br>3. 断连、状态过期、Episode 重置或服务端重启时自动隐藏执行工具，必须重新获取有效用户轮观测才恢复授权。 |
| `src/tool-execution.ts` | `ToolExecutionScheduler` | 支持按执行分组（默认 `'serial'`）串行或跨组并行调度工具，并在取消或前序失败时保证等待队列不被后续调用越权超车。 |
| `src/ask-user-question.ts` & `src/questions.ts` | `askUserQuestionExtension()`, `Questions` | 向模型注册 `ask_user_question` 工具，支持携带候选选项或预览图；在终端弹窗与 Gateway Web 端之间统一等待人工回复或取消。 |
| `src/gateway.ts` & `src/gateway-protocol.ts` & `src/submissions.ts` | `GatewayClient`, `Submissions` | 当 `.env` 配置了 `HPR_HARNESS_ID` 与 `HPR_HARNESS_NAME` 时启用；在 `127.0.0.1:8003` 启动快照/提交/工具查询 HTTP 服务，并定时向 Gateway `:8002` 推送纯文本对话镜像与工具实时运行状态（自动过滤图片、思维链和隐藏观测）；`Submissions` 负责客户端消息幂等去重与回执维护。 |
| `skills/*/SKILL.md` | 声明式业务技能 | 已内置 3 个技能：<br>- **`greet-guest`**：查 `memory` 中 `door` 坐标（缺省时调用 `ask_user_question` 询问操作员）→ `dimos` 导航至门口 → `dimos_check` 等待到达 → `speech__say` 欢迎 → `g1_manipulation__action_wave` 挥手。<br>- **`lead-guest-to-meeting-room`**：依次查 `door` 与 `meeting room` → 到门口挥手并播报引导语 → **`ask_user_question` 确认客人已就位** → 导航至会议室并语音提示到达。<br>- **`hello-world`**：基础连通性验证技能。 |

---

#### 2) `modules/hpr-core-memory`（Python / Qdrant + FastMCP，端口 `9993`）

为智能体提供跨会话、可检索、带版本控制的持久化记忆服务。

- **`embedding.py` (`MultilingualE5`)**：本地 CPU 加载 `intfloat/multilingual-e5-small`（384 维，支持中英文），按 E5 规范拼接 `query: ` / `passage: ` 前缀并做 L2 归一化，支持通过 `HPR_MEMORY_EMBEDDING_MODEL_PATH` 指定离线目录。
- **`models.py`**：定义两种强校验记忆体（`UUID4` 主键 + 从 1 递增的 `revision`）：
  - `TextMemory`：通用文本事实记忆。
  - `LocationMemory`：绑定 `map_id`（固定地图坐标系永久 ID）的平面位姿 `{x_m, y_m, yaw_radian}` 及同图唯一 `name`。
- **`storage.py` & `store.py`**：封装 Qdrant 本地文件模式（无独立外部数据库进程）。**每次服务启动都会在 `data/memory/memory_<UTC时间戳>` 下新建工作快照**（若指定了 `HPR_MEMORY_SNAPSHOT` 则先复制源快照再打开），防止运行期直接破坏历史归档。
- **`server.py`**：基于 `FastMCP` 暴露 `/mcp` 与 `/health`：
  - 7 个工具：`create`, `list`（UUID 字典序游标分页，无需计算向量）, `read`, `search_text`, `search_name_in_map`（先按 `map_id` 精确过滤再做语义排序，自动通过 Zenoh `MapIdentityProvider` 感知当前激活地图）, `update`, `delete`。
  - 变更保护：`update` / `delete` 必须携带预期 `revision`（乐观锁防覆盖）与调用方生成的 `request_id`（内存级幂等重试去重）。

---

#### 3) `modules/hpr-core-bridge-protocol`（Python 公共协议库）

- **`models.py` & `fixtures/schemas.json`**：固化版本 `1.0` 的桥接协议 Schema（观测清单、多相机新鲜度语义、机器人状态、策略运行状态、领域错误码）。
- **`serialization.py`**：将多路原始 JPEG 与元数据打包为带唯一快照 URI 的 MCP Resource 响应（复用缓存的编码结果避免重复压缩）。
- **`server.py` (`RobotBridgeServer`)**：封装官方 MCP Python SDK 1.30.0 的 Streamable HTTP 应用与诊断 REST 路由；默认施加安全限流（回环 Host/Origin 校验、控制请求体上限 `4 KiB`、最多 `32` 个空闲 MCP 会话、最多 `2` 个并发观测编码器，状态与取消使用独立工作线程）。
- **`current_map.py` (`MapIdentityProvider`)**：基于 Zenoh 实现当前地图 `map_id` 的 Queryable 协议，串联起 `hpr-bp-g1-bridge`（提供方）与 `hpr-core-memory`（消费方）。

---

### 5.2 Web 工作台、网关与录制重建层 (`hpr-bp-web*` & `hpr-bp-gateway`)

#### 4) `modules/hpr-bp-web-server`（Caddy，端口 `8443`）

- 仅包含核心配置文件 `Caddyfile` 与单元测试。
- `live` 模式下使用本地证书为 `app.hyperplanex.com:8443` 提供 HTTPS；`replay` 模式下仅绑定 `127.0.0.1:8443`。
- 路由分流规则：
  - `/v1/audio` → 重写为 `/stream` 并反向代理至 STT (`127.0.0.1:18092`)
  - `/v1/video/cameras/*/stream` → 反向代理至 Gateway (`127.0.0.1:8002`，设置 `flush_interval 100ms` 保障 MJPEG 低延迟)
  - `/v1/state`, `/v1/tools`, `/v1/skills`, `/v1/memories`, `/v1/messages*`, `/v1/questions/*`, `/v1/video/cameras`, `/v1/maps/costmap/latest`, `/v1/health`, `/v1/ready`, `/v1/replay*` → 原路径透传给 Gateway
  - 动态生成 `/workspace-mode.js` 注入 `window.HPR_REPLAY` 标志，其余路径托管 `modules/hpr-bp-web` 静态文件。

#### 5) `modules/hpr-bp-web`（原生 HTML/CSS/JavaScript）

无前端构建链、即改即用的浏览器工作台：

- **`index.html` & `layout.js` / `theme.js`**：整体布局、亮/暗主题切换、多语言支持与企业视觉规范（`KIRANA Light` + `Poppins Regular` + 主色 `#1A67F7`）。
- **`chat.js`**：轮询 `/v1/state` 与消息回执，渲染对话流、正在运行/已结束的工具调用卡片（含实际参数）以及 `ask_user_question` 交互回复框。
- **`voice.js` & `pcm-worklet.js`**：使用 AudioWorklet 采集浏览器麦克风 PCM 流，通过 `/v1/audio` WebSocket 实时推给 STT；支持按住录音、松手回填输入框编辑、上滑取消录音。
- **`skills.js`**：与输入框共享 `/skill` 自动补全和麦克风旁的技能按钮，选中后插入 `/skill:<name>` 指令发送。
- **`video.js`**：定时轮询 `/v1/video/cameras`，动态管理相机窗口；放大视图复用已有图像流不重复建连，断帧超 3 秒清空画面并后台重连。
- **`costmap.js`**：拉取 `/v1/maps/costmap/latest` 在共享 SVG 场景中绘制占据栅格、MID360 实时位姿与规划路径，并将与当前 `map_id` 精确匹配的 Memory 地标投影叠加，支持缩放/平移/旋转同步对齐。
- **`memory.js` & `replay.js` & `preview.js`**：记忆目录面板刷新、离线回放时间轴控制与媒体预览。

#### 6) `modules/hpr-bp-gateway`（Python / Litestar，端口 `8002`）

定位为 **单工作进程本地通信枢纽 + 观测录制/离线分析/场景重建工具集**。

**核心子模块划分**：

1. **实时 HTTP API 与同步层**：
   - `server.py`：定义全部 `/v1/*` 路由（`/v1/health`, `/v1/ready`, `/v1/state`, `/v1/tools`, `/v1/skills`, `/v1/memories`, `/v1/messages`, `/v1/messages/{turn_id}`, `/v1/questions/{question_id}/image|reply`, `/v1/video/cameras`, `/v1/video/cameras/{camera}/stream|depth`, `/v1/maps/costmap/latest` 及内部事件接收路由）。
   - `sync.py`、`submissions.py`、`questions.py`、`catalogs.py`、`models.py`：维护与 Harness `:8003` 的会话身份绑定（`harness_id` / `instance_id` / `session_id`），处理原子会话替换、消息转发与重启后状态对账。
2. **独立感知数据面（不依赖 Harness 存活）**：
   - `video.py`：每 5 秒（失败时 2 秒重试）向 TeleImager `GET_DATA` 查询可用相机与端口；按需订阅 ZMQ 图像流，单相机共享一个最新帧缓存与接收线程，向每个观看者以最高 10fps 转发原样 JPEG（MJPEG），最后一个观看者断开即停止收流；同时为 Rerun 转发对齐原始深度帧与相机内参。
   - `memory.py`：直连 `:9993/mcp` 翻页拉取全部记忆供前端展示。
3. **Rerun 实时可视化与录制/回放子系统**：
   - `rerun_camera.py`、`rerun_costmap.py`、`rerun_agent.py`、`rerun_recording.py`、`rerun_shutdown.py`：通过 Rerun 0.45 同步展示/录制多路 RGB、0–4m 伪彩映射深度图、Costmap、Harness 对话与 Memory 目录；配置 `HPR_API_GATEWAY_FILE` 后每个会话自动落盘 `.rrd` 文件。
   - `replay_archive.py` & `replay_server.py`：按 `log_time` 时间轴索引 `.rrd` 文件，同时驱动 Rerun Viewer 与浏览器端只读回放接口。
4. **录制分析与 MuJoCo 场景重建工具链**：
   - `analyze.py` & `analysis_summary.py`（`pixi run analyze`）：从 `.rrd` 自动截取带时间戳的关键帧视图并调用配置好的 VLM 生成 `summary.md`。
   - `build_env.py`（`pixi run build-env`）：配合 `.agents/skills/reconstruct-g1-environment/SKILL.md`，利用截图与 `/world/g1/head_camera/cloud` 3D 点云重建独立可运行的 MuJoCo `scene.xml` 与 `reconstruction.json`（含静态障碍物和带弹簧阻尼滑块关节的物理按钮模型）。

---

### 5.3 Unitree G1 感知、操控、导航与语音层 (`hpr-g1-camera`, `hpr-bp-*`, `unitree-sdk2-python`)

#### 7) `modules/hpr-g1-camera`（Python 3.10，运行于 G1 PC2）

- 源自固定上游版本的 TeleImager 封装（`src/teleimager/`），保留原生 `cam_config_server.yaml` 与 `teleimager-server --rs --no-affinity` 启动入口。
- 搭配 `DEPLOYMENT.md`、`setup_uvc.sh`、`setup_autostart.sh` 与 `examples/hpr-g1-camera.service`，在 G1 机载计算单元上以 systemd 服务常驻，通过 ZMQ 发布多路 RGB JPEG、对齐深度和配置元数据。

#### 8) `modules/hpr-bp-g1-bridge`（Python，端口 `8001`）

**只读**相机与地图桥接进程（继承 `hpr-core-bridge-protocol` 的 `RobotBridgeServer`）：

- **`launch.py` & `receiver.py` & `camera.py`**：启动后立即连接默认三路 ZMQ RGB 端点（`192.168.123.164:55555/55556/55557`），后台轮询 `:60000` 获取头部深度流与内参并缓存；每次启动在 `logs/camera/<timestamp>` 留存各路首帧校验图。
- **`session.py` & `server.py`**：
  - 暴露标准 MCP 资源 `robot://status`、`robot://observation/latest`（仅含 RGB，供模型快速观测）以及 `robot://cameras/cam_head/rgbd`（包含 JPEG + 原始 uint16 `.npy` 深度 + 标定参数 + 完整性诊断错误，供 `hpr-bp-g1` 精确三维感知）。
  - 暴露只读 MCP 工具 `observe()` 供多服务配置自动拉图。
  - 额外挂载 REST 路由 `GET /maps/costmap/latest` 供 Gateway 渲染导航图。
- **`costmap.py` & `map_identity.py`**：通过 Zenoh 订阅 dimOS 的 `map_context`、`map_global_costmap`、`map_odometry`、`map_path`；并在本地启动 `MapIdentityProvider` Queryable 响应 `hpr-core-memory` 对当前 `map_id` 的查询。
- **`dimos_camera.py`**：可独立复用的 TeleImager ZMQ → dimOS Image 转发器。

#### 9) `modules/hpr-bp-g1`（Python，端口 `9991`）

全仓库工程密度最高的机器人操作核心模块，严格分层为 **`perception/`、`motion/`、`runtime/`、`adapters/`、`prototype/`** 五大子包：

1. **视觉与场景感知 (`perception/`)**：
   - `camera.py`：RGB-D 报文解码、离线快照读写、带畸变模型的像素三维反投影（`pixi run g1-manipulation-point` 可免 DDS 单像素测距）。
   - `sam3.py`：本地 SAM 3 权重加载与开放词汇实例分割。
   - `scene.py`：将过滤后的头部深度点云转换至机器人根坐标系并体素化（`VoxelScene`），用于避障规划。
2. **运动学、碰撞与轨迹规划 (`motion/`)**：
   - `kinematics.py` & `robot.py` & `joints.py`：基于 **Pinocchio 4.1** 加载 G1 URDF 与旁侧 `robot.json` 相机外参标定；支持 29 个全身实测关节（未观测手指采用中立假设）。
   - `collision.py` & `voxel_collision.py`：URDF 连杆自碰撞检查 + 环境体素避障检查（移动连杆至预接触点前严格避障，末端直线进给段保持自碰撞与轨迹合法性校验）。
   - `planner.py` & `planning.py` & `curobo.py` & `curobo_collision.py` & `curobo_runtime.py`：
     - 定义求解器无关的 `Pose`、`Waypoint` 与多阶段轨迹状态机：`start → ready → approach → precontact_dwell → precontact_unwind → contact → dwell → retreat → return`。
     - **分级回退规划策略**：优先尝试直线 TCP 路径 → CPU 自由空间规划（候选搜索 + OMPL）→ 若在 Thor GPU 环境启用则调用 **cuRobo 0.9.0**（加载与 CPU 一致的体素长方体场景）。
   - `timing.py` & `trajectory.py` & `validation.py` & `workspace.py`：保留关节路径拐点的非均匀/均匀时间重参数化，自动拉长时间轴直至满足关节速度/加速度上限并经独立 URDF 校验通过。
3. **实时 DDS 硬件控制与安全看门狗 (`runtime/`)**：
   - `arm_sdk.py`：订阅 `rt/lowstate` 与 `rt/arm/action/state`，向 `rt/arm_sdk` 发布手臂指令（同时锁定腰部与未选中手臂，并通过 **电机 29 控制权权重** 平滑接管与释放）；内置挥手动作 `WAVE_ACTION_ID = 25`（`wave_under_head`）与释放指令 `99`。
   - `motion_safety.py` (`MotionSafety`)：高实时性安全状态机（`MOTION / HOLD / RECOVERY_HOLD / HANDOFF`），输出 `CONTINUE / WAIT / PAUSE / STOP / EMERGENCY` 决策。关键阈值（`ARM_SAFETY_LIMITS`）：
     - 状态超时：`STATE_TIMEOUT_S = 0.2s`；指令滞后：`COMMAND_LAG_S = 0.1s`
     - 关节跟踪误差上限：`2°`（持续超限 `0.2s` 触发保护）
     - 机身姿态变化阈值：`0.15°`；过渡限速：`0.5 rad/s`；刹停窗口：`0.2s`
     - 出现硬件故障、控制模式切换、机身晃动或写入超时时，立即取消剩余轨迹并平滑归还控制权。
   - `arm_dynamics.py` & `arm_recovery.py` & `shoulder_refinement.py`：重力前馈估计、异常中断后安全回退轨迹规划与肩部精细修正。
   - `gripper.py`：外部 G1 Dex1 夹爪控制（Unitree 参考行程 `0 ~ 5.4 rad`，默认张开比例 `0.4`），带实测位置反馈校验。
4. **能力型 MCP 服务与专项工作流 (`prototype/` & `adapters/`)**：
   - `prototype/mcp_server.py` (`CapabilityMCP`) & `tool_runtime.py` & `tools/registry.py`：
     - 注册工具目录：`observe`（冻结图像、实测关节角与接收时间戳）、`segment_objects`（SAM3 分割）、`localize_target`（像素反投影到机器人根系 3D 坐标）、`plan_motion`（只读规划预览，计划随观测过期，**不授予执行权**）、`action_wave`（胸前挥手）、`control_gripper`（夹爪开合），在 live 模式下额外注册 `execution` 以及带 Operator Bearer Token 鉴权的回收/跟踪 REST 接口。
     - `backends/` 抽象 `Live` 与 `Mock`（静态图/MuJoCo 仿真）两套后端，共用完全一致的工具契约。
   - `prototype/press_button/`：完整“定位并按压按钮”客户端与 Rerun 同步录制工具（保存 `data/recordings/<ts>-g1-sim.rrd`），支持 `--dry`（仅规划预览）、`--sim`（MuJoCo 闭环仿真）、`--execute`（预览并经操作员人工确认后触发实机执行）。
   - `adapters/`：独立命令行诊断工具（`arm_cli.py` 单关节诊断、`gripper_cli.py` 夹爪测试、`live_rerun.py` Rerun 入口、`sam3_demo.py` 分割测试、`mock_mcp.py` 固定图 Mock 服务）。

#### 10) `modules/hpr-bp-dimos-navigation`（Python，端口 `9994`）

- 极其精炼的单一职责 MCP 封装（`__main__.py`），服务名 `dimos_check`，暴露只读工具 `wait_for_navigation_arrived(timeout_s)`。
- 内部创建 MCP 客户端连接 `http://127.0.0.1:9990/mcp`，以 1.0 秒间隔轮询 `map_navigation_status`（兼容 JSON 与 Python `literal_eval` 字典文本返回），检测目标变更、取消、失败或 `state == 'idle' and planner_goal_reached == True`，超时返回 `outcome: "timeout"` 供上层决定继续等待还是终止。

#### 11) `modules/hpr-bp-speech`（Python，MCP `:9992` + TTS Worker `:18091`）

- **`src/hpr_tts/Qwen-tts/qwen_stream.py`**：基于 vLLM / Qwen3-TTS 的常驻本地 GPU 推理进程，提供流式 24 kHz PCM 合成接口与 `--check` 健康检查。
- **`src/hpr_bp_speech/server.py`**：暴露 MCP 工具 `say`，支持 `audio_backend = auto | local | g1`。
- **`src/hpr_bp_speech/g1_playback.py` (`G1Playback`)**：
  - 使用 49 阶 FIR 滤波器将 24 kHz PCM 实时重采样（`×2 ÷3`）至 **16 kHz / 16-bit mono**（`32 KB/s`，按 `0.2s` 切片）。
  - 通过 `unitree_sdk2py.g1.audio.g1_audio_client.AudioClient` 的 `PlayStream` / `PlayStop` 直推 G1 机载扬声器，内部用 `asyncio.Lock` 与 AnyIO `CancelScope(shield=True)` 确保被中断时也能干净下发停止指令，不锁死音频通道。

#### 12) `modules/hpr-bp-stt`（Python，WebSocket `:18092`）

- **`src/download.py` & `src/handy_stt/models.json`**：管理并 SHA256 校验本地模型包——**Silero VAD v6.2 (`silero-vad-v6.2-F32.gguf`)** + **Nemotron 3.5 Streaming ASR 0.6B (`nemotron-3.5-asr-streaming-0.6b-Q8_0.gguf` / `Q4_K_M`)**。
- **`src/handy_stream.py` & `src/stream_server.py` & `src/handy_stt/pipeline.py`**：基于 `transcribe-cpp` 提供纯离线流式语音转文字 WebSocket 服务（`/stream` + `/ready`），专供 Web 工作台语音输入。

#### 13) `modules/unitree-sdk2-python`（Vendor SDK）

- 从宇树上游固定 Commit (`814556d159...`) 检出并以 editable 模式安装，保留了低层指令 CRC 校验所需的本地共享库 `utils/lib/crc_*.so`，同时去除了上游对 `cyclonedds==0.10.2` 和旧版 OpenCV 的硬锁，使其与本仓库自编译的 CycloneDDS 0.10.5 兼容。

---

### 5.4 RoboDojo 仿真评测层 (`hpr-robodojo-*`)

#### 14) `modules/hpr-robodojo-bridge`（Python，端口 `8001`）

- 与内层策略运行在同一个 XPolicyLab 进程内（`launch.py`, `session.py`, `server.py`），不建立第二条仿真连接。
- **空闲保活设计**：当无策略运行时，`get_action` 返回空列表，评测端等待 1 秒再传下一帧观测，实现只刷新观测图像而不消耗仿真步数预算。
- **会话与独占锁**：每个 Episode 绑定唯一 `session_id`，任意时刻只允许一个策略运行（包含取消等待期）；Episode 结束时经 `bridge_episode_end` 将最终图像与官方评测判定（剥离自内层策略可见输入，防止特权信息泄露）汇总上报给外层 Harness。

#### 15) `modules/hpr-robodojo-llm-policy`（Python）

- 面向 RoboDojo 双臂 `arx_x5` 的无训练 VLM 闭环操作策略（`model.py`, `eval.py`, `deploy.py`, `core/{agent,config,evaluation,geometry,logs,motion,prompts,views}.py`）。
- 支持 Anthropic、DeepSeek、OpenRouter、ZenMux 四种兼容 Messages API 的后端，其模型选择与外层 Harness 完全独立（在 `eval.toml` 中配置）。
- 内循环直接消费高频多视角图像与关节状态，经 `geometry.py` 与 `motion.py` 做 IK 合法性校验后输出关节动作序列。

---

## 6. 端到端运行链路拆解

以真机 `bp` 模式下，用户在 Web 端语音输入或点击执行 **`/skill:greet-guest`** 为例，全链路数据流与控制流如下：

1. **语音/文本输入**：
   - 用户按住 Web 麦克风说话 → `pcm-worklet.js` 经 Caddy `:8443/v1/audio` 推流至 Handy STT (`:18092`) → 松手后识别文本填入输入框；或通过 `skills.js` 选中 `/skill:greet-guest` 并点击发送。
   - 浏览器 `POST /v1/messages` → Caddy → Gateway (`:8002`) → 附带 `(harness_id, instance_id, session_id)` 与客户端去重 ID 转发至 Harness (`:8003`)。
2. **观测注入与技能展开（Harness `RobotSession`）**：
   - Harness 识别 `/skill:greet-guest`，按 Pi 规则展开 `skills/greet-guest/SKILL.md` 指导步骤（但镜像回 Gateway 的消息仍保留原始简短指令，避免前端被大段 Prompt 刷屏）。
   - 发送给大模型前，`McpExtension` 自动调用 `g1_bridge` (`:8001/mcp`) 的 `observe()` 拉取最新头部/手腕 RGB 图像并作为隐藏观测注入上下文；`latestImagesOnly` 裁掉更早轮次的历史图像。
3. **多 MCP 工具编排执行**：
   - **记忆查询**：LLM 调用 `memory__search_name_in_map({"text": "door"})` → `hpr-core-memory` (`:9993`) 通过 Zenoh 询问 `g1_bridge` 当前 `map_id`，在 Qdrant 中定位 `door` 的 `(x_m, y_m, yaw_radian)`；若缺失则调用 `ask_user_question` 在 Web 端弹窗向操作员索要坐标。
   - **导航下发与有界等待**：LLM 调用 `dimos__set_map_navigation_goal` (`:9990`)，随后调用 `dimos_check__wait_for_navigation_arrived` (`:9994`) 阻塞等待到达确认（期间任意一步返回错误，批次熔断立即中止后续动作）。
   - **语音问候**：到达后调用 `speech__say` (`:9992`) → 请求 Qwen3-TTS (`:18091`) 流式生成 24 kHz PCM → `G1Playback` 重采样至 16 kHz 并通过 `AudioClient.PlayStream` 从 G1 机载扬声器播报。
   - **机械臂挥手**：语音完成后调用 `g1_manipulation__action_wave` (`:9991`) → `hpr-bp-g1` 经 `rt/arm_sdk` 与 `MotionSafety` 监控完成胸前挥手并平稳交还控制权。
4. **全链路实时可观测性**：
   - 全程 Gateway (`:8002`) 持续将文本回复、正在执行/已完成工具及其参数同步给 Web UI；独立直连的 TeleImager 视频流与 `g1_bridge` Costmap 在浏览器和 Rerun Viewer 中同步刷新与落盘 `.rrd`。

---

## 7. 核心工程设计与安全机制总结

| 维度 | 核心设计实现 | 解决的工程问题 |
| :--- | :--- | :--- |
| **物理安全与权限分级** | `plan_motion` 严格只读不附带执行权；规划结果绑定源观测有效期；真机执行（`press-button --execute` / `lead-guest`）必须人工确认；工具批次内前序失败即熔断，**永不自动重放机械动作** | 防止大模型幻觉、过时图像或网络超时重发导致机器人误撞 |
| **底层控制实时保护** | `MotionSafety` 以 0.2s 超时、2° 跟踪误差、0.15° 机身姿态偏移为硬红线，电机 29 权重平滑接管/释放并锁定非目标肢体 | 保障宇树 G1 真机在上位机崩溃、卡顿或受外力扰动时安全停机与交权 |
| **多模态上下文防膨胀** | `latestImagesOnly` 仅向模型传递最新一帧观测或工具结果图，旧图以历史标记替代；桥接层传输上限支持 128 MiB 无损原图不二次缩放 | 在保持高精度视觉识别的同时控制推理延迟与 Token 成本 |
| **进程故障隔离与无损恢复** | Gateway (`:8002`) 与 Harness (`:8003`) 双向快照对账；相机 MJPEG、Costmap、Memory 目录均由 Gateway 独立拉取，不依赖 Harness 存活 | Harness 重启不黑屏、Gateway 重启不丢消息回执、单一辅助 MCP 宕机不拖垮主对话 |
| **跨地图与跨会话一致性** | 引入永久 `map_id`（贯穿 `global_map.json` → `g1_bridge` Zenoh Queryable → `hpr-core-memory` → Web `costmap.js`）与乐观锁 `revision` + `request_id` | 让不同时间保存的同一物理场地地图共享地标记忆，并在缩放/平移/重试下保持精确一致 |

---

## 8. 常用开发、部署与测试命令速查

所有命令均在 `~/src/agent-harness` 仓库根目录执行：

```bash
# 1. 环境安装与初始化
pixi install --locked -e backpack    # 主运行环境 (Python 3.12 + Node 22 + Caddy + DDS + dimOS + cuRobo)
pixi install --locked -e g1          # G1 PC2 机载相机环境 (Python 3.10 + RealSense)
pixi install --locked -e robodojo    # RoboDojo 仿真评测环境 (Python 3.11)
pixi run setup                       # 安装 Git pre-commit 钩子
pixi run download                    # 下载并校验 Qwen TTS 与 Handy STT 模型权重

# 2. 启动主工作流（加 -- --dry-run 可仅校验配置不启动进程）
pixi run compose dev                 # 无硬件本地全栈开发模式
pixi run compose bp                  # Unitree G1 完整实机 Backpack 栈
pixi run compose bp --rerun          # G1 实机栈 + Rerun 实时可视化
pixi run compose dev replay          # Web + Rerun 离线回放 .rrd 录制
pixi run compose bp press-button --dry|--sim|--execute   # 按按钮专项工作流
pixi run compose robodojo            # RoboDojo 仿真评测栈

# 3. 单服务独立启动与诊断
pixi run webserver                   # 仅启动 Caddy (https://app.hyperplanex.com:8443)
pixi run gateway                     # 仅启动 Gateway (:8002)
pixi run memory                      # 仅启动 Qdrant Memory MCP (:9993)
pixi run g1-bridge                   # 仅启动 G1 相机/地图桥接 (:8001)
pixi run hpr-g1-camera               # 在 G1 PC2 上启动 TeleImager 相机服务
pixi run g1-manipulation-point --u 320 --v 240  # 单像素 RGB-D 测距诊断
pixi run g1-arm / pixi run g1-gripper           # 机械臂/夹爪手动诊断 CLI
pixi run analyze / pixi run build-env           # 录制分析与 MuJoCo 场景重建

# 4. 质量检查与自动化测试
pixi run fmt                                                             # 全仓库格式与规则检查
pixi run -e backpack npm --prefix modules/hpr-core-harness run check     # TypeScript 类型检查
pixi run test-cli                                                        # CLI 参数与默认值测试
pixi run test-mcp                                                        # 离线 MCP 与脚本化 Pi 集成测试
pixi run test-gateway                                                    # Gateway 同步/MJPEG/重启恢复测试
pixi run test-memory                                                     # Memory CRUD/检索/重试测试
pixi run test-g1-manipulation && pixi run test-capabilities              # G1 运动学/规划/能力契约测试
pixi run test-speech && pixi run test-g1-camera-rgbd                     # 语音传输与 RealSense 离线测试
```
