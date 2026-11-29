# FS0 v2 复核

v2 按 P3 固定来源记录判定源文件，将需要人工判断的片段按 v2 数据协议复核、合组或隔离。原始扫描、逐段索引、对账、重采样校准和资源预算来自 v1。本次复核保存了判定更新前的两份文档。

从 `G1_work` 读取交付文件并验证其大小和内容。

```zsh
.venv/Supermimic/bin/python -B -m data_tools.fs0_report verify runs/bones-full-20261125-inventory-v2
```

原始扫描和校准的入口见 [v1 复跑记录](../bones-full-20261125-inventory-v1/reproduce.md)。v2 复核直接使用已完成的测量。最终训练数据由 FS1 转换、筛选和划分后生成。
