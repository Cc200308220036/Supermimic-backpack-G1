# 单片段首次运行

实际命令从 G1_work 执行。

```bash
.venv/Supermimic/bin/python -B -m training.train_backpack single p4-single-20261125
```

`training.jsonl` 保留首三轮有效学习更新。迭代 10 的第四轮更新录制 Actor 的 CUDA Graph 时，自动微分报出 `AccumulateGrad` 持有默认 CUDA 流引用。初版梯度诊断直接使用训练 Actor，在首批 CapturedUpdate 前运行。后续入口把该诊断移到最后一次学习更新之后。

第 0 轮重载的首次检查比较了单环境评测与八环境训练的地形环境数。随后在建评测环境前核对训练配置，单环境只用于加载和物理回放。
