"""针对站立部署副本做离线替身测试，并记录可复核的时序与模型信息。"""

import argparse
from contextlib import nullcontext
import csv
from io import StringIO
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from threading import Lock, Thread
from time import monotonic_ns
from types import SimpleNamespace as Record
from unittest.mock import Mock, patch

import numpy as np
import onnx
from onnx.reference import ReferenceEvaluator

from standing_handover_fixed import observe_robot as observation
from standing_handover_fixed import robot_runtime as runtime
from standing_handover_fixed import robot_standing as standing
from standing_handover_fixed.remote_control import RemoteStopped


ROOT = Path(__file__).resolve().parents[2]
TRACE_FIELDS = (
    "source", "run", "sample", "event", "scheduled_ns", "state_received_ns",
    "snapshot_begin_ns", "snapshot_end_ns", "observe_begin_ns", "observe_end_ns",
    "reference_ready_ns", "infer_begin_ns", "infer_end_ns", "postprocess_end_ns",
    "target_ready_ns", "publish_begin_ns", "publish_end_ns", "state_age_ns",
    "action_age_ns", "elapsed_ns", "start_offset_ns", "outcome",
)


class Clock:
    def __init__(self):
        self.now = 1_000_000_000

    def read(self):
        return self.now

    def wait(self, deadline):
        self.now = max(deadline, self.now)

    def sleep(self, seconds):
        self.now += round(seconds * 1e9)


def fixture(field):
    package = standing.StandingPackage(field / "assets/standing.npz")
    with np.load(field / "assets/standing.npz", allow_pickle=False) as bundle:
        q, quat = bundle["captured_q"], bundle["captured_quat"]
        command = bundle["captured_command"]
        extension = bundle["captured_extension"]
    state_message = Record(
        tick=999, sample_info=Record(publication_handle=7), crc=1,
        wireless_remote=bytes(40), imu_state=Record(quaternion=quat, gyroscope=np.zeros(3)),
        mode_machine=package.captured_mode[0], mode_pr=package.captured_mode[1],
        motor_state=[Record(q=value, dq=0.0, tau_est=0.0, mode=int(i < 29), temperature=[25, 25])
                     for i, value in enumerate([*q, *np.zeros(len(extension))])],
    )
    command_message = Record(mode_machine=state_message.mode_machine, mode_pr=state_message.mode_pr,
                             motor_cmd=[Record(**dict(zip(observation.COMMAND_FIELDS, row, strict=True)))
                                        for row in np.vstack((command, extension))])
    return package, state_message, command_message


def probe_drive(field, case, timing, slow_write_ns=5_000_000):
    clock = Clock()
    package, state_message, command_message = fixture(field)
    observer, switcher, writer = Mock(), Mock(), Mock(handle=8)
    observer.gaps_since.return_value = []
    release_codes = {"release_failed": 3102, "release_timeout": 3104}
    original_received = clock.now - (59_374_885 if case == "old_source" else 10_000_000)
    sends = []
    stopped = False
    state_received = None
    seeded_target_ns = None
    polls = 0

    def latest():
        nonlocal state_received, polls
        polls += 1
        changed_before = case == "source_changed_before_release" and polls >= 3
        changed_after = case == "source_changed" and switcher.ReleaseMode.called
        handle = 9 if changed_before or changed_after else 7
        publishing_again = case == "official_reappears" and polls >= 6
        received = clock.now - 1_000_000 if case == "not_quiet" or publishing_again else original_received
        state_received = clock.now - 200_000
        state = observation.Reading(state_received, 1, state_message)
        original = observation.Reading(received, handle, command_message)
        publishers = {handle: received} if changed_before else {7: original_received, handle: received}
        return state, original, publishers

    def remote():
        return clock.now, 0, clock.now if stopped else 0

    def release():
        nonlocal stopped
        if case == "selected_state_rejected":
            state_message.motor_state[0].dq = 0.3
        if case == "operator_stopped":
            stopped = True
        if case == "log_write_failed_after_release":
            log.finished.set()
            log._write()
        return release_codes.get(case, 0), None

    def send(frame):
        nonlocal seeded_target_ns
        start = clock.now
        if not sends:
            np.testing.assert_array_equal(frame, observation.command_values(command_message))
        sends.append(start)
        duration = slow_write_ns if case in ("slow_writer", "stale_target_after_write") else 250_000
        clock.now += duration
        timing.append(dict(
            source="mock_clock", run=case, sample=len(sends), event="publish",
            publish_begin_ns=start, publish_end_ns=clock.now, elapsed_ns=duration,
            state_received_ns=state_received, state_age_ns=start - state_received,
            action_age_ns=start - (original_received if seeded_target_ns is None else seeded_target_ns),
            outcome="raised" if case == "first_write_failed" or len(sends) == 4 else "returned",
        ))
        if seeded_target_ns is None:
            seeded_target_ns = clock.now
        if case == "first_write_failed" or len(sends) == 4:
            raise RuntimeError("离线发送替身结束")

    def test_thread(*args, **kwargs):
        # 保存实际日志行为，发送试验只隔离推理线程。
        if kwargs.get("name") == "standing-log":
            return Thread(*args, **kwargs)
        return Mock()

    observer.latest.side_effect = latest
    observer.remote.side_effect = remote
    switcher.ReleaseMode.side_effect = release
    writer.send.side_effect = send
    with TemporaryDirectory() as temp, (
        patch.object(runtime, "MotorWriter", return_value=writer)
    ):
        folder = Path(temp)
        log = None
        if case in ("log_full_after_release", "log_write_failed_after_release"):
            events_stream = Mock() if case == "log_write_failed_after_release" else StringIO()
            if case == "log_write_failed_after_release":
                events_stream.write.side_effect = OSError("离线日志写入故障")
            log = runtime.DriveLog(folder, events_stream, StringIO())
        if case == "log_full_after_release":
            for _ in range(log.pending.maxsize - 1):
                log.event(event="queued")
        with (
            patch.object(runtime, "wait_for_remote_start"),
            patch.object(runtime, "monotonic_ns", side_effect=clock.read),
            patch.object(runtime, "wait_until", side_effect=clock.wait),
            patch.object(runtime, "sleep", side_effect=clock.sleep),
            patch.object(standing, "monotonic_ns", side_effect=clock.read),
            patch.object(runtime, "DriveLog", side_effect=runtime.DriveLog if log is None else lambda *_: nullcontext(log)),
            patch.object(runtime, "Thread", side_effect=test_thread),
            patch.object(runtime.gc, "isenabled", return_value=False),
        ):
            error = None
            try:
                runtime.drive(observer, switcher, package, folder)
            except (RuntimeError, RemoteStopped) as problem:
                error = str(problem)
            assert error is not None, case
        events = [json.loads(line) for line in (folder / "events.jsonl").read_text().splitlines()]
    assert writer.close.call_count == 1, case
    release_count = 0 if case in ("old_source", "source_changed_before_release") else 1
    assert switcher.ReleaseMode.call_count == release_count, case
    assert len(switcher.mock_calls) == release_count, case
    assert len(sends) == {"first_write_failed": 1, "slow_writer": 4, "stale_target_after_write": 2}.get(case, 0), case
    assert len([event for event in events if event["event"] == "first_motor_frame"]) == int(
        case in ("slow_writer", "stale_target_after_write")
    )
    if case == "slow_writer":
        repeated = max(2_000_000, slow_write_ns)
        np.testing.assert_array_equal(np.diff(sends), [slow_write_ns + 2_000_000, repeated, repeated])
    if case == "stale_target_after_write":
        assert error == "底层发送或目标更新时间超过 40 毫秒"
    if case == "log_full_after_release":
        assert log.pending.full() and log.error == "站立日志队列已满"
    if case == "log_write_failed_after_release":
        assert log.error == "站立日志写入失败：离线日志写入故障"
    failure = next((event for event in events if event["event"] == "takeover_failed"), {})
    return dict(case=case, release_calls=release_count, sends=len(sends), stage=failure.get("stage"),
                error=error, publisher_closed=True)


def probe_mode():
    with TemporaryDirectory() as folder, (
        patch.object(sys, "argv", ["robot_runtime", "--interface", "test", "--send"])
    ):
        with (
            patch.object(runtime, "run_folder", return_value=Path(folder)),
            patch.object(runtime, "Observer"), patch.object(runtime, "StandingPackage"),
            patch.object(runtime, "ModeQuery", side_effect=TimeoutError) as query,
            patch.object(runtime, "shadow", return_value=True) as shadow,
            patch.object(runtime, "motion_switcher"), patch.object(runtime, "drive") as drive,
        ):
            runtime.main()
    assert query.call_count == 0 and drive.call_count == 1
    assert shadow.call_args.kwargs["query"] is None
    return dict(mode_queries=0, entered_drive=True)


def probe_feedback(field):
    package, state_message, _ = fixture(field)
    observer = observation.Observer.__new__(observation.Observer)
    observer.lock = Lock()
    observer.last_state = None
    observer.state_gaps = []
    observer.state_gap_max_ns = 0
    observer.remote_stop_ns = 0
    observer.remote_buttons = None
    observer.official_damping_requested = False
    observer.recording = None
    time = 1_000_000_000
    scenarios = (
        (999, 7, 1), (999, 7, 1), (998, 7, 1), (0xffffffff, 7, 1),
        (0, 7, 1), (1, 8, 1), (2, 8, 0),
    )
    for i, (tick, source, check_value) in enumerate(scenarios):
        message = Record(**vars(state_message))
        message.tick = tick
        message.sample_info = Record(publication_handle=source)
        message.crc = check_value
        received = time + i * 19_000_000
        with patch.object(observation, "monotonic_ns", return_value=received):
            observer._state(message)
        assert observer.last_state.received_ns == received
        assert observer.last_state.handle == source
        assert observer.last_state.message.tick == tick
    reading = observer.last_state
    reading.message.motor_state[0].temperature = [120, 120]
    reading.message.motor_state[0].tau_est = 500.0
    with patch.object(standing, "monotonic_ns", return_value=reading.received_ns + 1000):
        state, _, _ = package.validate_state(reading)
    assert state[0, 2] == 500.0
    return dict(accepted_device_samples=[list(row) for row in scenarios],
                synthetic_feedback_nm=500, synthetic_temperature_c=120)


def probe_shadow(field, timing):
    clock = Clock()
    package, state_message, command_message = fixture(field)
    observer = Mock()
    plan = Mock()
    command = observation.command_values(command_message)
    waits = 0

    def latest():
        return (observation.Reading(clock.now - 200_000, 1, state_message),
                observation.Reading(clock.now - 200_000, 7, command_message),
                {7: clock.now - 200_000})

    def wait(deadline):
        nonlocal waits
        waits += 1
        clock.wait(deadline)
        if waits == 2:
            clock.now += 7_393_666

    def calculate(*_):
        if waits == 2:
            clock.now += 19_820_831
        else:
            clock.now += 4_000_000
        return command

    observer.latest.side_effect = latest
    observer.gap_measurement.return_value = 0, []
    plan.command.side_effect = calculate
    with TemporaryDirectory() as temp, patch.object(runtime, "SHADOW_WARMUP_STEPS", 1):
        folder = Path(temp)
        with (
            patch.object(runtime, "StandingPlan", return_value=plan),
            patch.object(runtime, "SHADOW_SECONDS", .09),
            patch.object(runtime, "monotonic_ns", side_effect=clock.read),
            patch.object(runtime, "wait_until", side_effect=wait),
            patch.object(standing, "monotonic_ns", side_effect=clock.read),
        ):
            assert not runtime.shadow(observer, package, folder)
        summary = json.loads((folder / "shadow.json").read_text())
        assert summary["deadline_misses"] == 1 and not summary["ready"]
        timing.extend(shadow_rows(folder / "shadow.npz", "mock_clock", "shadow_27ms"))
    return summary


def shadow_rows(path, source, name):
    with np.load(path, allow_pickle=False) as data:
        for index, values in enumerate(zip(
            data["time_ns"], data["state_received_ns"], data["compute_ns"], data["cycle_ns"], strict=True
        )):
            begin, received, compute, elapsed = map(int, values)
            ready = begin + compute
            yield dict(source=source, run=name, sample=index, event="shadow_frame",
                       scheduled_ns=ready - elapsed, state_received_ns=received,
                       snapshot_end_ns=begin, target_ready_ns=ready, state_age_ns=begin - received,
                       elapsed_ns=elapsed, start_offset_ns=elapsed - compute,
                       outcome="over_20ms" if elapsed >= 20_000_000 else "within_20ms")


def log_replay(field, timing):
    package = standing.StandingPackage(field / "assets/standing.npz")
    package.session = ReferenceEvaluator(str(field / "assets/policy_motion.onnx"))
    for path in sorted((field / "runs").glob("*/shadow.npz")):
        timing.extend(shadow_rows(path, "g1_historical", path.parent.name))
        with np.load(path, allow_pickle=False) as rec:
            plan = standing.StandingPlan(package, rec["planned_command"][0], rec["state"][0], rec["rotation"][0])
            q_states, rotations, gyros = rec["state"], rec["rotation"], rec["gyro"]
        for index in range(25):
            plan.command(0, q_states[index], rotations[index], gyros[index])
        plan = standing.StandingPlan(package, plan.original, q_states[0], rotations[0])
        measured = []
        for index in range(len(q_states)):
            begin = monotonic_ns()
            state, base, gyro = q_states[index], rotations[index], gyros[index]
            received = monotonic_ns()
            row = dict(source="local_replay", run=path.parent.name, sample=index, event="calculate",
                       snapshot_begin_ns=begin, snapshot_end_ns=received, state_received_ns=received)
            observe = plan.control.observe

            def observed(*args):
                row["observe_begin_ns"] = monotonic_ns()
                observe(*args)
                row["observe_end_ns"] = monotonic_ns()

            def inferred(history, goal):
                row["reference_ready_ns"] = row["infer_begin_ns"] = monotonic_ns()
                action = package.infer(history, goal)
                row["infer_end_ns"] = monotonic_ns()
                return action

            package.geometry.separation(state[:, 0], base)
            with patch.object(plan.control, "observe", observed):
                target = plan.command(min(index, plan.handover_steps), state, base, gyro, infer=inferred)
            row["postprocess_end_ns"] = monotonic_ns()
            package.validate_frame(target, state)
            row["target_ready_ns"] = monotonic_ns()
            row["state_age_ns"] = row["target_ready_ns"] - received
            row["elapsed_ns"] = row["target_ready_ns"] - begin
            row["outcome"] = "replayed"
            measured.append(row)
        timing.extend(measured)
        duration_ms = np.asarray([r["elapsed_ns"] for r in measured]) / 1e6
        print("回放", path.parent.name, len(measured), np.quantile(duration_ms, [.5, .95, .99, 1]).tolist())


def model_manifest(field):
    deployment = ROOT / "G1_work/standing_handover_fixed"
    field_model = (field / "assets/policy_motion.onnx").read_bytes()
    configs, models, zero_actions = {}, {}, {}
    for label in ("076000", "084000"):
        folder = ROOT / f"checkpoint_test/motion-10frames-round-{label}"
        checkpoint = folder / "configuration.json"
        if label == "084000":
            checkpoint = (ROOT / "G1_work/runs/bones-seed-backpack-ground-2cm-32000"
                          / "official-motion-only-proprio10-encoder-fix-200000/checkpoints/iter-083999/configuration.json")
            assert (folder / "actor.pt").read_bytes() == (checkpoint.parent / "actor.pt").read_bytes()
        config = json.loads(checkpoint.read_text())
        configs[label] = config
        asset = folder / "policy_motion.onnx"
        model = onnx.load(asset)
        onnx.checker.check_model(model, full_check=True)
        zero_actions[label] = ReferenceEvaluator(model).run(["actions"], {
            "history": np.zeros((1, 10, 93), dtype=np.float32),
            "goal": np.zeros((1, 640), dtype=np.float32),
        })[0]
        inputs, outputs = [], []
        for entries, destination in ((model.graph.input, inputs), (model.graph.output, outputs)):
            for entry in entries:
                kind = entry.type.tensor_type
                destination.append(dict(name=entry.name, shape=[dim.dim_value for dim in kind.shape.dim],
                                        dtype=onnx.TensorProto.DataType.Name(kind.elem_type)))
        models[label] = dict(
            file=str(asset.relative_to(ROOT)), file_bytes=asset.stat().st_size,
            training_configuration=str(checkpoint.relative_to(ROOT)), completed_rounds=config["completed_rounds"],
            training_iteration=config["iteration"], model_version=model.model_version,
            ir_version=model.ir_version, opsets=[value.version for value in model.opset_import],
            equal_to_g1_snapshot=asset.read_bytes() == field_model, inputs=inputs, outputs=outputs,
        )
    assert models["076000"]["equal_to_g1_snapshot"] and not models["084000"]["equal_to_g1_snapshot"]
    assert models["076000"]["inputs"] == models["084000"]["inputs"]
    assert models["076000"]["outputs"] == models["084000"]["outputs"]
    assert not np.allclose(zero_actions["076000"], zero_actions["084000"])
    ship_files = ("control.py", "geometry.py", "observe_robot.py", "remote_control.py", "robot_runtime.py",
                  "robot_standing.py", "standing_sequence.py", "vendor_standing.py",
                  "locked_standing.json", "assets/standing.npz", "assets/policy_motion.onnx")
    for name in ship_files:
        assert (deployment / name).read_bytes() == (field / name).read_bytes(), name

    package = standing.StandingPackage(deployment / "assets/standing.npz")
    training_control = ROOT / "checkpoint_test/configs/robot/g1_backpack_control_contract.json"
    rows = json.loads(training_control.read_text())["joints"]
    config_matches = {}
    for label, config in configs.items():
        layout = config["layout"]
        config_matches[label] = [name for name, data in package.layout.items()
                                 if np.array_equal(data, layout[name])]
        assert set(config_matches[label]) == set(package.layout)
        assert layout["joint_names"] == list(standing.NAMES)
    for key, values in (("kp_nm_per_rad", package.kp), ("kd_nm_s_per_rad", package.kd),
                        ("soft_joint_limit_rad", package.soft_limits), ("torque_limit_nm", package.torque_limits)):
        np.testing.assert_array_equal(values, [row[key] for row in rows])
    return dict(
        snapshot="上一轮从 G1 指定目录读取的文件，含两段 2026 年 12 月 5 日记录",
        runtime_entry="G1_work/standing_handover_fixed/robot_runtime.py",
        reference_generator="G1_work/standing_handover_fixed/robot_standing.py:233",
        reference_geometry="G1_work/standing_handover_fixed/geometry.py:51",
        model_selection="当前入口按固定路径加载 76000；84000 为本地候选",
        comparison_method="逐字节比较、ONNX 图元信息、训练保存轮次及配置数组比较",
        zero_input_action_max_difference=float(np.abs(zero_actions["076000"] - zero_actions["084000"]).max()),
        model_assets=models, equal_snapshot_files=list(ship_files),
        deployment_layout=package.layout, matching_training_fields=config_matches,
        training_control=str(training_control.relative_to(ROOT)),
        standing_asset="G1_work/standing_handover_fixed/assets/standing.npz",
        standing_asset_bytes=(deployment / "assets/standing.npz").stat().st_size,
        reference="接管实测关节角与骨盆朝向生成单个固定目标，骨盆后移 0.040 米",
        transfer_steps_each=package.transfer_steps, captured_mode=package.captured_mode.tolist(),
        joint_mapping=[
            dict(model_index=i, motor_slot=i, joint_name=name, sign_in_code=1,
                 kp=float(package.kp[i]), kd=float(package.kd[i]),
                 soft_limit_rad=package.soft_limits[i].tolist(), torque_limit_nm=package.torque_limits[i].tolist())
            for i, name in enumerate(standing.NAMES)
        ],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--field-copy", type=Path, required=True, help="G1 只读副本的本地目录")
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    timing = []
    manifest = model_manifest(args.field_copy)
    (args.output / "MODEL_MANIFEST.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    for case in ("selected_state_rejected", "release_failed", "release_timeout", "operator_stopped",
                 "source_changed_before_release", "source_changed", "old_source", "not_quiet", "first_write_failed",
                 "log_full_after_release", "slow_writer"):
        print(probe_drive(args.field_copy, case, timing))
    print("模式", probe_mode())
    print("反馈", probe_feedback(args.field_copy))
    print("首帧时序", probe_shadow(args.field_copy, timing))
    log_replay(args.field_copy, timing)
    assert not any(name in sys.modules for name in ("cyclonedds", "unitree_sdk2py"))
    with (args.output / "TIMING_TRACE.csv").open("w", newline="", encoding="utf-8") as file:
        trace = csv.DictWriter(file, fieldnames=TRACE_FIELDS)
        trace.writeheader()
        trace.writerows(timing)
    print("时序记录行数", len(timing))


if __name__ == "__main__":
    main()
