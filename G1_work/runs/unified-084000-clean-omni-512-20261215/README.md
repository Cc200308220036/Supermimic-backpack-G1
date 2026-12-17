# 方案 A：基于 `084000` 冻结底座的提容 `(512, 512, 256)` 一步到位干净全向重训

- **底座**：`motion-10frames-round-084000`（`iter-083999`，11/11 按键 + 48/48 动作冠军底座）
- **冻结保护**：全程 `--runner.velocity-encoder-only True`，`obs_normalizer`、`goal_normalizers.motion`、`encoders.motion`、`shared_decoder` 与原 `084000` **100% 逐字节一致**（零遗忘、零退化）
- **提容升级**：`velocity_encoder` 从 `MLP(256, 256)`（313k 参数）提容至 **`MLP(512, 512, 256)`**（880k 参数，2.8× 容量），导出 ONNX 仍保持标准 `[1, 933] -> [1, 29]` 接口，Thor 真机部署 `velocity-deployment` 无需改动即可直接切换加载
- **一步合齐全部已验证配方（25,000 轮，每 2,500 轮保存，预计 ~3～3.5 小时）**：
  1. `v2` 59,806 宽步清洗运动库 + 168 段自然走/跑 + 64 段镜像配对干净侧移/倒走教师池（`omni_teacher_pool.json`，开启 `arm_aux=0.85`）
  2. 自然轻触防猛撞手距约束 + 全向左右对称与防单手怪异抬肩（`side ≤ 20°`, `rev ≤ 26°`）
  3. 低速 `0.10～0.50 m/s` 去内八（`toe_in_weight=0.14`）与去 X 腿（`knee_inward_weight=0.10`）先验 + 高速直立护栏
  4. **新增 `±0.15 / ±0.20 m/s` 低速侧移与倒走训练档位**：
     - `side_vy`: `[-1.25, -0.75, -0.30, -0.20, -0.15, 0.15, 0.20, 0.30, 0.75, 1.25]`
     - `reverse_vx`: `[-0.15, -0.20, -0.30, -0.75, -1.25]`
  5. 平衡前走/侧移/倒走/原地正反转向/起停采样（`walk_stop=0.30, combined=0.16, long_zero_turn=0.54`；`forward=0.72, side=0.14, reverse=0.08, diagonal=0.06`）

## 启动命令

```bash
cd /home/jeir/cyw/SuperMimic_ws/G1_work/runs/unified-084000-clean-omni-512-20261215
./start.sh
```
