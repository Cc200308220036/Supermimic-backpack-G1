"""用弹簧键帽比较定时收手与目标反力提前收手。"""

import argparse
import importlib.util
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

from force_return import TARGET_FORCE_N, ForceReturn


HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--video", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    path = HERE.parent / "中位按键全身仿真" / "simulate.py"
    spec = importlib.util.spec_from_file_location("palm_simulation", path)
    simulation = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(simulation)
    with np.load(HERE / "palm_inward.npz", allow_pickle=False) as reference:
        q, attitude, goals, hand_attitude, marker, times = (
            reference[key] for key in ("q", "attitude", "goals", "hand_attitude", "marker", "waypoint_times_s")
        )
    package = simulation.a483.A483Package(simulation.STANDING, simulation.LIMITS)
    package.load_model(simulation.CHECKPOINT)

    summaries, traces = {}, {}
    for name, stiffness, offset_x in (("original_button", 350., 0.), ("higher_reaction_button", 2000., -.020)):
        button_marker = marker + [offset_x, 0., 0.]

        def fixture(model_spec):
            simulation.add_fixture(model_spec, button_marker)
            model_spec.joint(simulation.BUTTON).stiffness = np.array([stiffness, 0., 0.])

        with patch.object(simulation.scene, "BUNDLE", simulation.STANDING):
            _, controller, feet, _, _ = simulation.scene.build_scene(fixture)
        model = controller.model
        model.opt.noslip_iterations = 10
        model.geom_friction[sorted(set.union(*controller.foot_geoms)), 0] = 1.0
        force_return = ForceReturn(times, package.dt)
        trace, result = simulation.run(package, controller, feet, q, attitude, (goals, hand_attitude),
                                       force_test=(force_return, button_marker))
        simulation.summarize(trace, result, len(q), package, controller, button_marker)
        result.update(spring_stiffness_n_per_m=stiffness, button_offset_x_m=offset_x, force_return=force_return.result(),
                      peak_axial_force_n=float(trace["axial_force"].max()))
        summaries[name] = result
        traces.update({f"{name}_{key}": value for key, value in trace.items()})
        print(name, json.dumps(result, ensure_ascii=False), flush=True)
        if args.video and name == "higher_reaction_button":
            simulation.render_video(model, trace, button_marker, len(q), package.dt, args.output / "掌心朝内反力收手.mp4")
    report = {"target_force_n": TARGET_FORCE_N, "force_input": "仿真键信号取每个控制周期的轴向接触力均值",
              "period_s": package.dt, "cases": summaries}
    (args.output / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    np.savez_compressed(args.output / "trajectory.npz", **traces)


if __name__ == "__main__":
    main()
