# G1 + 背包（mjlab / SuperMimic）

用 `xmls/` 整个替换 `mjlab_research/src/mjlab/asset_zoo/robots/unitree_g1/xmls/`，不用改代码。

与原版的区别：`torso_link` 下多一个背包 body（`comp_Sol_bag_SLDASM_base_link`，4.1 kg，box 碰撞体）。仍是 29 dof，整机 37.44 kg。

背包惯量为估算值。

## Mac 本地预览

在已安装 MuJoCo 的环境中运行：

```bash
python /Users/cyw/Desktop/HyperplaneX/g1_backpack_mjlab/preview_model.py
```

预览默认关闭重力和约束力，机器人保持展示姿态；场景包含地面，相机初始对准机器人。
这只是模型预览，没有平衡控制或 SuperMimic 策略。

```bash
python /Users/cyw/Desktop/HyperplaneX/g1_backpack_mjlab/preview_model.py --check
python /Users/cyw/Desktop/HyperplaneX/g1_backpack_mjlab/preview_model.py --physics
```

`--check` 只编译模型并打印信息。`--physics` 启用无控制物理，机器人会落地、倒下；
添加地面并不会让机器人自动站稳。预览场景 `xmls/scene_preview.xml` 不是训练场景，
执行器和仿真参数仍需在接入策略时与云端训练环境对齐。
