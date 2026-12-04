#!/usr/bin/env bash
set -euo pipefail
task_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
runtime_root="${G1_RUNTIME_ROOT:-/home/jeir/cyw/SuperMimic_ws/G1_work}"
if [[ -z "${DISPLAY:-}" && -z "${WAYLAND_DISPLAY:-}" ]] && command -v systemctl >/dev/null 2>&1; then
  # 终端缺少显示变量时，沿用当前用户已登录的桌面会话。
  while IFS='=' read -r desktop_name desktop_value; do
    case "$desktop_name" in
      DISPLAY|WAYLAND_DISPLAY|XAUTHORITY)
        if [[ -n "$desktop_value" && -z "${!desktop_name:-}" ]]; then
          export "$desktop_name=$desktop_value"
        fi
        ;;
    esac
  done < <(systemctl --user show-environment 2>/dev/null || true)
fi
export PYTHONPATH="$task_root/G1_work:$task_root/supermimic-main/src:$task_root/mjlab_research/src${PYTHONPATH:+:$PYTHONPATH}"
exec "$runtime_root/.venv/Supermimic/bin/python" -m deploy.play_velocity \
  "$runtime_root/runs/bones-seed-backpack-ground-2cm-32000/formal-motion-velocity-50000-retry/checkpoints/iter-049999" \
  --compare-checkpoint "$runtime_root/runs/bones-seed-backpack-ground-2cm-32000/official-velocity-from-080000-proprio10/navigation-heading-10000/logs/SuperMimic-GenCoord-G1/2026-12-03_10-05-30/checkpoints/step-010000" \
  --compare-checkpoint "$runtime_root/runs/velocity-expanded-training-design/palm-comparison/weight-005/logs/SuperMimic-GenCoord-G1/2026-12-03_20-53-09/checkpoints/step-001000" \
  --named-compare-checkpoint "$runtime_root/runs/velocity-expanded-training-design/slow-walk-finetune/logs/SuperMimic-GenCoord-G1/2026-12-04_09-36-08/checkpoints/step-000250" "步长修正" \
  --named-compare-checkpoint "$runtime_root/runs/velocity-expanded-training-design/retimed-walk-finetune/logs/SuperMimic-GenCoord-G1/2026-12-04_10-47-46/checkpoints/step-000250" "时间重采" \
  --named-compare-checkpoint "$runtime_root/runs/velocity-expanded-training-design/retimed-transition-finetune/logs/SuperMimic-GenCoord-G1/2026-12-04_11-18-23/checkpoints/step-000250" "变速匹配" \
  --named-compare-checkpoint "$runtime_root/runs/velocity-expanded-training-design/hand-clearance-finetune/logs/SuperMimic-GenCoord-G1/2026-12-04_12-14-12/checkpoints/step-000250" "双手间距" \
  --start-with-compare \
  "$@"
