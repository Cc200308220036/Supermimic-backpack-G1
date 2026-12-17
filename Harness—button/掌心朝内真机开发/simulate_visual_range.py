"""用不同位置的键帽验证掌心朝内轨迹的视觉修正范围。"""

import argparse
import importlib.util
from itertools import product
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

from force_return import ForceReturn
from visual_target import MAX_VISUAL_CORRECTION_M, corrected_hand_attitude, corrected_tip, correction_weights, visual_offset


HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--video", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    source = HERE.parent / "中位按键全身仿真" / "simulate.py"
    spec = importlib.util.spec_from_file_location("palm_simulation", source)
    simulation = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(simulation)
    with np.load(HERE / "palm_inward.npz", allow_pickle=False) as reference:
        q, attitude, goals, hand_attitude, marker, times = (
            reference[key] for key in ("q", "attitude", "goals", "hand_attitude", "marker", "waypoint_times_s")
        )
    package = simulation.a483.A483Package(simulation.STANDING, simulation.LIMITS)
    package.load_model(simulation.CHECKPOINT)
    weights = correction_weights(np.arange(len(q)) * package.dt, times)

    def scene_for(key):
        with patch.object(simulation.scene, "BUNDLE", simulation.STANDING):
            _, controller, feet, _, _ = simulation.scene.build_scene(lambda spec: simulation.add_fixture(spec, key))
        model = controller.model
        model.opt.noslip_iterations = 10
        model.geom_friction[sorted(set.union(*controller.foot_geoms)), 0] = 1.0
        return controller, feet

    cases = []
    closest = None
    reference_contacts = set()
    for direction in product((0, 1, -1), repeat=3):
        vector = np.asarray(direction, dtype=float)
        distance = np.linalg.norm(vector)
        key = marker + vector * (MAX_VISUAL_CORRECTION_M / distance if distance else 0.0)
        offset = visual_offset(key, marker)
        controller, feet = scene_for(key)
        feedback = ForceReturn(times, package.dt)
        plan = corrected_tip(goals, weights, offset), corrected_hand_attitude(hand_attitude, weights, offset)
        trace, result = simulation.run(package, controller, feet, q, attitude, plan, force_test=(feedback, key))
        simulation.summarize(trace, result, len(q), package, controller, key)
        contacts = set(result["right_arm_self_contacts"])
        if not distance:
            reference_contacts = contacts
        introduced_contacts = sorted(contacts - reference_contacts)
        shoulder_gap = result["min_right_shoulder_backpack_clearance_mm"]
        passed = bool(result["stop"] is None and result["completed_motion_frames"] == len(q)
                      and result["button_pressed"] and result["button_released"]
                      and result["button_peak_travel_mm"] < 1000 * simulation.wall_buttons.TRAVEL
                      and not result["nonhand_button_contacts"] and not result["pole_contacts"]
                      and not introduced_contacts and result["left_right_gain_match"]
                      and result["motion_palm_inward_angle_max_deg"] < 90 and shoulder_gap > 0)
        result.update(direction=direction, marker_m=key.tolist(), offset_mm=(offset * 1000).tolist(),
                      new_right_arm_self_contacts=introduced_contacts,
                      peak_axial_force_n=float(trace["axial_force"].max()), force_return=feedback.result(), passed=passed)
        cases.append(result)
        print(direction, passed, f"行程 {result['button_peak_travel_mm']:.2f} 毫米",
              f"按压 {result['button_longest_press_s']:.2f} 秒", f"右肩至背包 {shoulder_gap:.2f} 毫米",
              introduced_contacts, result["pole_contacts"], flush=True)
        if closest is None or shoulder_gap < closest[0]:
            closest = shoulder_gap, key, trace, result

    closest_gap, key, trace, result = closest
    report = {"reference_marker_m": marker.tolist(), "maximum_offset_m": MAX_VISUAL_CORRECTION_M,
              "sample_count": len(cases), "pass_count": sum(case["passed"] for case in cases),
              "video_direction": result["direction"], "cases": cases}
    (args.output / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if args.video:
        controller, _ = scene_for(key)
        x, y, z = result["offset_mm"]
        heading = f"右肩最小间距 {closest_gap:.1f} 毫米   键位偏移 ({x:+.0f}, {y:+.0f}, {z:+.0f}) 毫米"
        simulation.render_video(controller.model, trace, key, len(q), package.dt,
                                args.output / "视觉修正边界复跑.mp4", heading=heading)


if __name__ == "__main__":
    main()
