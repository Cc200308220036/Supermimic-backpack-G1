# P0 工程基线完成记录

日期：2026 年 11 月 24 日。快照：`p0-20261124-v1`。

开发电脑：Mac。远端核对和同步目标：Linux 5090，`jeir@10.90.70.18:/home/jeir/cyw/SuperMimic_ws`。

## 验收范围

本次收尾仅覆盖基线、配置登记和文件同步，不进行 P1 的 GPU 环境安装/测试、数据下载或模型训练。

| P0 要求 | 完成证据 |
| --- | --- |
| 目录和进展入口 | 主指引、STATUS、阶段记录已建立并同步 |
| Mac 环境 | `configs/baseline/mac_environment.json`，Python 3.13.18，记录 25 个已安装包名称和版本 |
| 机器人基线 | `configs/baseline/robot_baseline.json` 和 `configs/robot/g1_backpack_asset_manifest.json` |
| 机器人关键参数 | 29 关节、一个浮动关节、显式质量 37.441142 kg、背包 4.1 kg、惯量估算声明；原 XML 无执行器 |
| 两端路径 | `configs/paths.example.yaml`，明确 Mac 的配套 mjlab 位于 HyperplaneX 根下 |
| 官方版本 | SuperMimic `5fb92297ab4fe3d86629d9f0c635334791bb0d5f`；mjlab `379c55e88b1dec73f93943e524a879b2ebbf45c5` |
| 自定义代码版本方式 | SHA256 文件快照，尚未创建自定义 Git 远端 |
| 排除规则 | `.gitignore`；同步时另行排除数据、运行产物、缓存及本机覆盖配置 |
| 运行模式区分 | 现有静态预览与 `--physics` 无控制模式已说明；策略闭环入口尚未实现 |
| 同步验证 | G1_work 全部基线文件与文件清单一致，manifest 自身单独比较哈希；资产和上游代码未变化 |

## 同步方法和冲突处理

收尾前通过 SSH 只读检查远端：`G1_work` 无文件，不存在远端开发修改；两个官方仓库 commit 未变且工作树干净。

同步来源与目标：

```text
/Users/cyw/Desktop/HyperplaneX/Supermimic/G1_work/
    → jeir@10.90.70.18:/home/jeir/cyw/SuperMimic_ws/G1_work/
```

采用 rsync archive/checksum 模式，不使用 `--delete`，排除 `.git`、`.venv`、缓存、`data/`、`runs/`、`artifacts/`、凭证与本机路径覆盖文件。
未来服务器产生代码修改后，先比较并合并，不能照搬本轮“远端为空”的前提覆盖文件。

快照清单在 `configs/baseline/p0_file_manifest.json`，枚举基线文件的相对路径、大小和 SHA256，不包含清单自身以避免自引用。
同步后在服务器只读重算文件清单，逐项比较，并单独核对 manifest 文件哈希。

## 基线更正

此前仅在 `Supermimic/` 下寻找配套 mjlab，遗漏了 Mac 已有的 `/Users/cyw/Desktop/HyperplaneX/mjlab_research`。
本次确认该 Git 仓库的 commit 与服务器一致、工作树干净；没有移动目录、修改源码或安装该仓库。
Mac 不承担训练，其配套库无需与服务器同样配置 editable 安装路径；未来代码应选择明确的机器路径 profile。

## 限制与下一步

- P0 通过，不代表 P1 通过；尚未验证 PyTorch、Warp、GPU 仿真或 BPTT。
- 远端系统 Python 3.12.3 仅作为系统基线，实际训练解释器需 P1 核查。
- 不下载 BONES，不安装或升级依赖，不开始正式训练。
- 下一步在 Linux 5090 执行 P1；Mac 接收检查结果并维护相同文档版本。
- 本次记录和所有基线文件均不包含密码或访问 token。
