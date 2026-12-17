"""比较掌心朝内轨迹在关节负载下的按键、到位和超时收手。"""

import argparse
import importlib.util
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

from force_return import ForceReturn
from press_alignment import ARM_TARGET_SPEED_RAD_S, PressAlignment
from visual_target import corrected_hand_attitude, corrected_tip, correction_weights, visual_offset


HERE = Path(__file__).resolve().parent
# 取上次真机按压静差估算的肩三轴和肘的等效负载，单位牛米。
ARM_LOAD_NM = np.array([.73, .47, .87, .49])
HIGH_ELBOW_LOAD_NM = np.array([.73, .47, .87, 2.10])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--marker", type=float, nargs=3, required=True, help="相对双足中点和地面的键帽坐标，单位米")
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
    key = np.array(args.marker)
    offset = visual_offset(key, marker)
    package = simulation.a483.A483Package(simulation.STANDING, simulation.LIMITS)
    package.load_model(simulation.CHECKPOINT)
    weights = correction_weights(np.arange(len(q)) * package.dt, times)
    plan = corrected_tip(goals, weights, offset), corrected_hand_attitude(hand_attitude, weights, offset)

    with patch.object(simulation.scene, "BUNDLE", simulation.STANDING):
        _, controller, feet, _, _ = simulation.scene.build_scene(lambda model: simulation.add_fixture(model, key))
    model = controller.model
    model.opt.noslip_iterations = 10
    model.geom_friction[sorted(set.union(*controller.foot_geoms)), 0] = 1

    cases = {}
    for name, load, check_arrival, y_feedback in (
        ("original", ARM_LOAD_NM, False, False),
        ("aligned", ARM_LOAD_NM, True, False),
        ("y_feedback", ARM_LOAD_NM, True, True),
        ("higher_elbow_load", HIGH_ELBOW_LOAD_NM, True, True),
    ):
        force_return = ForceReturn(times, package.dt)
        alignment = PressAlignment(times, package.dt, lateral_feedback=y_feedback) if check_arrival else None
        trace, result = simulation.run(
            package, controller, feet, q, attitude, plan, force_test=(force_return, key),
            alignment=alignment, arm_load_nm=load,
        )
        simulation.summarize(trace, result, len(q), package, controller, key)
        gate = trace["frame"] == force_return.approach
        pressing = ((trace["frame"] * package.dt >= times[6]) & (trace["frame"] * package.dt <= times[7])
                    & ~trace["returning"])
        lateral_error = np.linalg.norm(trace["finger"][pressing, 1:] - key[1:], axis=1) * 1000
        before_advance = trace["frame"] <= force_return.approach
        active = (trace["frame"] >= 0) & (trace["frame"] < len(q))
        indices = trace["frame"][active]
        targets = plan[0] if alignment is None else alignment.goals(plan[0], key)
        y_error = 1000 * (trace["finger"][active, 1] - targets[indices, 1])
        sections = {
            "lift": indices * package.dt < times[4],
            "press": pressing[active],
            "near_key": ((indices > force_return.approach) & (indices < force_return.withdraw)
                         & (key[0] - trace["finger"][active, 0] <= .015) & ~trace["returning"][active]),
            "lower": indices * package.dt >= times[9],
        }
        result.update(
            arm_load_nm=load.tolist(),
            arrival=alignment.result() if alignment is not None else None,
            approach_lateral_error_mm=float(np.linalg.norm(trace["finger"][gate][-1, 1:] - key[1:]) * 1000)
            if gate.any() else None,
            press_lateral_error_mm=float(np.median(lateral_error)) if pressing.any() else None,
            peak_travel_before_advance_mm=float(1000 * trace["travel"][before_advance].max()),
            peak_axial_force_n=float(trace["axial_force"].max()),
            force_return=force_return.result(),
            y_feedback=y_feedback,
            y_error_mm={
                stage: {"rms": float(np.sqrt(np.mean(y_error[select] ** 2))),
                        "peak_abs": float(np.abs(y_error[select]).max())}
                for stage, select in sections.items() if select.any()
            },
        )
        cases[name] = result
        print(name, f"键帽行程 {result['button_peak_travel_mm']:.2f} 毫米",
              f"到位 {result['arrival']}", f"右肩至背包 {result['min_right_shoulder_backpack_clearance_mm']:.2f} 毫米",
              result["stop"], flush=True)
        if name == "y_feedback":
            video_trace = trace

    report = {
        "marker_m": key.tolist(), "offset_mm": (1000 * offset).tolist(),
        "lateral_tolerance_mm": 1000 * PressAlignment.LATERAL_TOLERANCE_M,
        "forward_tolerance_mm": 1000 * PressAlignment.FORWARD_TOLERANCE_M,
        "stable_s": PressAlignment.STABLE_S, "wait_limit_s": PressAlignment.WAIT_LIMIT_S, "cases": cases,
    }
    (args.output / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    aligned, corrected, higher_load = cases["aligned"], cases["y_feedback"], cases["higher_elbow_load"]
    y_before = aligned["y_error_mm"]
    y_after = corrected["y_error_mm"]
    improved_y_error = all(
        stage in y_after and (stage not in y_before or y_after[stage]["rms"] < y_before[stage]["rms"])
        for stage in ("lift", "near_key", "lower")
    )
    completed = all(
        case["completed_motion_frames"] == len(q) and case["stop"] is None
        and case["min_right_shoulder_backpack_clearance_mm"] > 0
        and not case["pole_contacts"] and not case["nonhand_button_contacts"]
        and case["left_right_gain_match"] and case["motion_palm_inward_angle_max_deg"] < 90
        for case in cases.values()
    )
    if not (completed and corrected["arrival"]["outcome"] == "到位"
            and corrected["peak_travel_before_advance_mm"] == 0
            and corrected["button_pressed"] and corrected["button_released"]
            and improved_y_error
            and corrected["first_hold_arm_target_speed_rad_s"] <= ARM_TARGET_SPEED_RAD_S + 1e-7
            and higher_load["arrival"]["outcome"] == "到位等待超时"
            and higher_load["button_peak_travel_mm"] == 0):
        raise RuntimeError("按键、超时收手或右肩间距验证未通过，请查看 summary.json")
    if args.video:
        simulation.render_video(model, video_trace, key, len(q), package.dt,
                                args.output / "指尖Y向校正.mp4", heading="指尖 Y 向反馈校正")


if __name__ == "__main__":
    main()
