# P0 背包 G1 资产同步记录

日期：2026 年 11 月 24 日。

执行位置：Mac 发起 rsync，通过 SSH 写入 Linux 5090 的指定资产目录；随后在服务器只读计算文件哈希。

## 来源与目标

- Mac 来源：`/Users/cyw/Desktop/HyperplaneX/g1_backpack_mjlab/`。
- SSH：`jeir@10.90.70.18`。
- 远端目标：`/home/jeir/cyw/SuperMimic_ws/g1_backpack_mjlab/`。
- 内容：README、预览程序、机器人 XML、预览场景与全部 STL 网格。

## 操作和验证

使用 rsync 的 archive 与 checksum 模式同步，排除 `.DS_Store`、`__pycache__` 和 `.pyc`；未使用删除选项。
源目录未发现符号链接。传输退出码为 0。

传输后分别在 Mac 和服务器枚举文件，比较每个相对路径、字节数与 SHA256：

| 检查 | 结果 |
| --- | --- |
| 文件数 | 40 |
| 总字节数 | 28027238 |
| 路径与大小 | 全部一致 |
| SHA256 | 40 个文件全部一致 |
| 机器人 XML SHA256 | `7bd675d81fea0c66ac182d842680d6064333286ffa7625ed0c0046f7871cc935` |

完整清单保存在 [资产 manifest](../../configs/robot/g1_backpack_asset_manifest.json)。

## 验收范围与下一步

资产同步子任务通过。该结果不表示服务器已安装训练依赖或运行了模型。
本次未执行远端 MuJoCo 编译、物理仿真、数据集下载或训练，未修改官方源码。
`G1_work` 的本地文档和资产 manifest 尚未同步到服务器。

后续在 P1 检查训练环境，在 P2 使用这些资产组装背包任务并验证执行器与正常物理。
