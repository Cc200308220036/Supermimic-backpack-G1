# P0 远端工作空间初始化记录

日期：2026 年 11 月 24 日。

执行电脑：Mac 发起 SSH；目录创建、Git 克隆和仓库检查实际在 Linux 5090 主机执行。

## 任务范围

按用户指令创建 `/home/jeir/cyw/SuperMimic_ws` 下的约定目录，克隆两个官方仓库。
本次不下载数据集，不安装依赖，不运行训练。P0 的远端目录初始化子任务通过；
完整 P0 尚包含自定义代码/资产同步和环境基线登记，未全部完成。

## 前置检查

- 连接：`jeir@10.90.70.18`，SSH 22，认证成功。
- 指定工作根目录存在，初始化前为空。
- 远端 Git：`2.43.0`。
- 读取工作目录祖先位置的 `AGENTS.md`：本次检查未发现。
- 创建与克隆范围仅限指定工作空间；未更改远端账号、SSH 或全局 Git 配置。

## 实际操作

在 `/home/jeir/cyw/SuperMimic_ws` 创建：

```text
g1_backpack_mjlab/
G1_work/
├── docs/stages/
├── configs/{robot,data,train,eval}/
├── assets/
├── data_tools/
├── training/
├── evaluation/
├── deploy/
├── tests/
├── patches/
├── data/
│   ├── raw/bones_seed/
│   ├── processed/bones_seed/
│   └── manifests/
├── runs/
└── artifacts/
```

随后执行的 Git 克隆命令（完整克隆，未使用 shallow clone）：

```bash
git -c http.lowSpeedLimit=1024 -c http.lowSpeedTime=60 clone --quiet https://github.com/HybridRobotics/supermimic.git supermimic-main
git -c http.lowSpeedLimit=1024 -c http.lowSpeedTime=60 clone --quiet https://github.com/HybridRobotics/mjlab_research.git mjlab_research
```

执行前检查两个目标不存在，未覆盖已有仓库；Git `-c` 参数仅针对本次命令。

## 检查结果

| 仓库 | origin | commit | 分支 | 工作树 |
| --- | --- | --- | --- | --- |
| `supermimic-main` | `https://github.com/HybridRobotics/supermimic.git` | `5fb92297ab4fe3d86629d9f0c635334791bb0d5f` | `main` | 干净 |
| `mjlab_research` | `https://github.com/HybridRobotics/mjlab_research.git` | `379c55e88b1dec73f93943e524a879b2ebbf45c5` | `main` | 干净 |

通过 `remote get-url origin`、`rev-parse HEAD`、`branch --show-current` 和
`status --porcelain` 核对；两者均存在 `pyproject.toml`。
目录清单检查通过，`G1_work/data` 中没有文件。远端命令最终退出码为 0。

## 未完成与下一步

- 两个版本的训练兼容性仍需 P1 验证；克隆成功不等于依赖可运行。
- 没有创建 `.venv`、安装软件、导入 GPU 包或运行仿真。
- 没有下载动作数据，背包资产目录尚为空。
- Mac 的自定义代码、文档与资产尚未同步，远端尚无本记录和主指引副本。
- 下一步执行电脑：Mac 组织版本化同步；5090 检查既有环境及配套依赖。

密码不保存在记录、脚本或命令示例中。
