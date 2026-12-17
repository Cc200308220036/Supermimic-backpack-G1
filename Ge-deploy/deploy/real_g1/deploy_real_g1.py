"""Main Unitree G1 29-DoF real-robot & unitree_mujoco Python deployer for SuperMimic ONNX models.

Usage examples:
  1) Read-only sensor sanity check (NEVER publishes rt/lowcmd):
     python -m deploy.real_g1.deploy_real_g1 <bundle_dir> --iface eth0 --clip <clip_id_or_npz> --dry-run

  2) Sim2Sim via unitree_mujoco (CycloneDDS loopback + keyboard control):
     python -m deploy.real_g1.deploy_real_g1 <bundle_dir> --sim --clip <clip_id_or_npz> --keyboard

  3) Real Unitree G1 deployment (on PC2 or wired Ethernet):
     python -m deploy.real_g1.deploy_real_g1 <bundle_dir> --iface eth0 --clip <clip_id_or_npz> --release-mode
"""

from __future__ import annotations

import argparse
import enum
import queue
import select
import signal
import sys
import termios
import threading
import time
import tty
from pathlib import Path

import numpy as np

from deploy.real_g1.dds_bridge import G1DDSBridge
from deploy.real_g1.policy_engine import SuperMimicPolicyEngine, quat_wxyz_to_mat
from deploy.real_g1.remote_controller import KeyMap, RemoteController


class FSMState(enum.Enum):
    PASSIVE = "PASSIVE"
    MOVE_TO_INIT = "MOVE_TO_INIT"
    HOLD_INIT = "HOLD_INIT"
    POLICY_RUN = "POLICY_RUN"
    DAMPING = "DAMPING"


class NonBlockingKeyboard:
    """Optional single-key terminal input for unitree_mujoco or headless bench testing."""

    def __init__(self, enabled: bool) -> None:
        self.enabled = enabled and sys.stdin.isatty()
        self._queue: queue.Queue[str] = queue.Queue()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._orig_term = None

    def start(self) -> None:
        if not self.enabled:
            return
        self._orig_term = termios.tcgetattr(sys.stdin)
        tty.setcbreak(sys.stdin.fileno())
        self._thread = threading.Thread(target=self._loop, name="keyboard_reader", daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        while not self._stop.is_set():
            ready, _, _ = select.select([sys.stdin], [], [], 0.05)
            if ready:
                ch = sys.stdin.read(1)
                if ch:
                    self._queue.put(ch.lower())

    def poll(self) -> list[str]:
        keys: list[str] = []
        while True:
            try:
                keys.append(self._queue.get_nowait())
            except queue.Empty:
                break
        return keys

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=0.5)
        if self._orig_term is not None:
            termios.tcsetattr(sys.stdin, termios.TCSADRAIN, self._orig_term)


class TelemetryLogger:
    """Lightweight in-memory flight recorder saved to .npz on exit."""

    def __init__(self, log_dir: Path | None) -> None:
        self.log_dir = log_dir
        self.rows: dict[str, list] = {
            "t": [],
            "fsm": [],
            "frame": [],
            "q_sdk": [],
            "dq_sdk": [],
            "quat_wxyz": [],
            "gyro_pelvis": [],
            "action_policy": [],
            "target_q_sdk": [],
            "inference_ms": [],
            "tilt_deg": [],
        }

    def record(
        self,
        t: float,
        fsm: str,
        frame: int,
        q_sdk: np.ndarray,
        dq_sdk: np.ndarray,
        quat_wxyz: np.ndarray,
        gyro_pelvis: np.ndarray,
        action_policy: np.ndarray,
        target_q_sdk: np.ndarray,
        inference_ms: float,
        tilt_deg: float,
    ) -> None:
        if self.log_dir is None:
            return
        self.rows["t"].append(t)
        self.rows["fsm"].append(fsm)
        self.rows["frame"].append(frame)
        self.rows["q_sdk"].append(q_sdk.copy())
        self.rows["dq_sdk"].append(dq_sdk.copy())
        self.rows["quat_wxyz"].append(quat_wxyz.copy())
        self.rows["gyro_pelvis"].append(gyro_pelvis.copy())
        self.rows["action_policy"].append(action_policy.copy())
        self.rows["target_q_sdk"].append(target_q_sdk.copy())
        self.rows["inference_ms"].append(inference_ms)
        self.rows["tilt_deg"].append(tilt_deg)

    def save(self, clip_id: str) -> Path | None:
        if self.log_dir is None or not self.rows["t"]:
            return None
        self.log_dir.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime("%Y%m%d_%H%M%S")
        out = self.log_dir / f"g1_real_{clip_id}_{stamp}.npz"
        np.savez_compressed(
            out,
            t=np.asarray(self.rows["t"], dtype=np.float64),
            fsm=np.asarray(self.rows["fsm"]),
            frame=np.asarray(self.rows["frame"], dtype=np.int32),
            q_sdk=np.asarray(self.rows["q_sdk"], dtype=np.float32),
            dq_sdk=np.asarray(self.rows["dq_sdk"], dtype=np.float32),
            quat_wxyz=np.asarray(self.rows["quat_wxyz"], dtype=np.float64),
            gyro_pelvis=np.asarray(self.rows["gyro_pelvis"], dtype=np.float32),
            action_policy=np.asarray(self.rows["action_policy"], dtype=np.float32),
            target_q_sdk=np.asarray(self.rows["target_q_sdk"], dtype=np.float32),
            inference_ms=np.asarray(self.rows["inference_ms"], dtype=np.float32),
            tilt_deg=np.asarray(self.rows["tilt_deg"], dtype=np.float32),
        )
        return out


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("bundle", type=Path, help="Path to exported bundle directory containing deploy_config.json & policy_motion.onnx")
    parser.add_argument("--onnx", type=Path, default=None, help="Optional override path for ONNX policy file")
    parser.add_argument("--clip", type=str, default=None, help="Clip ID in deploy_config.json or path to a .npz motion file")
    parser.add_argument("--list-clips", action="store_true", help="List available clip IDs in the bundle and exit")
    parser.add_argument("--iface", type=str, default=None, help="Network interface (e.g. eth0, enp3s0, lo)")
    parser.add_argument("--domain-id", type=int, default=0, help="CycloneDDS domain ID (default: 0)")
    parser.add_argument("--sim", action="store_true", help="unitree_mujoco mode (defaults iface to 'lo', skips MotionSwitcherClient)")
    parser.add_argument("--dry-run", action="store_true", help="Read-only sensor inspection mode (never publishes rt/lowcmd)")
    parser.add_argument("--release-mode", action="store_true", help="Release G1 built-in high-level sport mode via MotionSwitcherClient")
    parser.add_argument("--keyboard", action="store_true", help="Enable terminal single-key FSM control (s=init, r=run, d=damping, q=quit)")
    parser.add_argument("--init-target", choices=("clip0", "default"), default="clip0", help="Target pose for MOVE_TO_INIT (default: clip0)")
    parser.add_argument("--init-duration", type=float, default=3.0, help="Interpolation duration to initial pose in seconds (default: 3.0)")
    parser.add_argument("--kp-scale", type=float, default=1.0, help="Global multiplier on policy KP gains (default: 1.0)")
    parser.add_argument("--kd-scale", type=float, default=1.0, help="Global multiplier on policy KD gains (default: 1.0)")
    parser.add_argument("--damping-kd", type=float, default=5.0, help="Joint damping KD in DAMPING safety state (default: 5.0)")
    parser.add_argument("--max-tilt-deg", type=float, default=55.0, help="Pelvis tilt angle cutoff in degrees (default: 55.0)")
    parser.add_argument("--watchdog-s", type=float, default=0.15, help="Max allowed rt/lowstate staleness before DAMPING (default: 0.15s)")
    parser.add_argument("--cmd-hz", type=float, default=200.0, help="Background rt/lowcmd publish rate in Hz (default: 200)")
    parser.add_argument("--end-mode", choices=("hold_last", "loop", "stop"), default="hold_last", help="Behavior when motion clip ends")
    parser.add_argument("--no-yaw-align", action="store_true", help="Disable initial yaw alignment (for debugging only)")
    parser.add_argument("--skip-manifest", action="store_true", help="Skip SHA-256 manifest verification")
    parser.add_argument("--log-dir", type=Path, default=None, help="Directory to save flight telemetry .npz")
    return parser.parse_args()


def run_dry_loop(bridge: G1DDSBridge, engine: SuperMimicPolicyEngine, remote: RemoteController) -> None:
    print("[DRY-RUN] Read-only mode: rt/lowcmd is DISABLED. Press Ctrl+C to exit.")
    print("[DRY-RUN] Verify: standing proj_g ~= [0, 0, -1], mode_machine > 0, joint signs & remote buttons.")
    while True:
        snap = bridge.get_state()
        if snap is not None:
            remote.update(snap.wireless_remote)
            r_imu = quat_wxyz_to_mat(snap.quat_wxyz)
            proj_g = -r_imu[2]
            tilt = float(np.degrees(np.arccos(np.clip(r_imu[2, 2], -1.0, 1.0))))
            q_err = np.max(np.abs(snap.q_sdk - engine.default_q_sdk))
            print(
                f"age={bridge.state_age_s()*1e3:4.1f}ms | mode_machine={snap.mode_machine} | "
                f"tilt={tilt:5.1f}deg | proj_g=[{proj_g[0]:+.2f},{proj_g[1]:+.2f},{proj_g[2]:+.2f}] | "
                f"gyro=[{snap.gyro_pelvis[0]:+.2f},{snap.gyro_pelvis[1]:+.2f},{snap.gyro_pelvis[2]:+.2f}] | "
                f"max|q-q_def|={q_err:.3f} | btn={remote.active_names()}"
            )
        time.sleep(0.2)


def main() -> None:
    args = parse_args()
    engine = SuperMimicPolicyEngine(
        args.bundle,
        onnx_path=args.onnx,
        verify_manifest=not args.skip_manifest,
        use_yaw_align=not args.no_yaw_align,
        end_mode=args.end_mode,
    )

    if args.list_clips:
        for entry in engine.list_bundle_motions():
            print(f"{entry['clip_id']}  (frames={entry['frames']}, fps={entry['fps']}, split={entry.get('split')})")
        return

    if args.clip is None:
        first_walk = engine.config.get("protocol", {}).get("first_walk")
        if first_walk:
            clip_selector = first_walk
        else:
            motions = engine.list_bundle_motions()
            if not motions:
                raise SystemExit("No motions in bundle; please provide --clip <path/to/motion.npz>")
            clip_selector = motions[0]["clip_id"]
    else:
        clip_selector = args.clip

    clip = engine.load_clip(clip_selector)
    kp_sdk = engine.kp_sdk * float(args.kp_scale)
    kd_sdk = engine.kd_sdk * float(args.kd_scale)
    init_pose_sdk = engine.clip_init_pose_sdk(0) if args.init_target == "clip0" else engine.default_q_sdk.copy()

    iface = args.iface or ("lo" if args.sim else "eth0")
    print(
        f"[INIT] Loaded ONNX policy (history={engine.history_length}x{engine.sensor_dim}, "
        f"goal={engine.goal_dim}, dt={engine.policy_dt}s, clip={clip.clip_id} [{clip.num_frames} frames])"
    )
    print(
        f"[INIT] DDS iface={iface!r}, domain_id={args.domain_id}, sim={args.sim}, "
        f"dry_run={args.dry_run}, yaw_align={engine.use_yaw_align}, init_target={args.init_target}"
    )

    bridge = G1DDSBridge(iface, domain_id=args.domain_id, dry_run=args.dry_run, cmd_hz=args.cmd_hz)
    remote = RemoteController()
    keyboard = NonBlockingKeyboard(args.keyboard or args.sim)
    logger = TelemetryLogger(args.log_dir)

    shutdown_requested = False

    def _handle_sig(_signum, _frame):
        nonlocal shutdown_requested
        shutdown_requested = True

    signal.signal(signal.SIGINT, _handle_sig)
    signal.signal(signal.SIGTERM, _handle_sig)

    try:
        if args.release_mode and not args.sim and not args.dry_run:
            bridge.release_high_level_mode()

        print("[DDS] Waiting for rt/lowstate...")
        snap = bridge.wait_for_state(timeout_s=15.0)
        print(f"[DDS] Connected! mode_machine={snap.mode_machine}")

        if args.dry_run:
            run_dry_loop(bridge, engine, remote)
            return

        keyboard.start()
        state = FSMState.PASSIVE
        bridge.set_passive()

        move_start_q = snap.q_sdk.copy()
        move_start_t = time.monotonic()
        run_t0 = time.monotonic()
        tick = 0
        zeros29 = np.zeros(29, dtype=np.float32)

        print(
            "\n=== FSM CONTROLS ===\n"
            "  Remote:   [START] -> MOVE_TO_INIT | [A] (in HOLD_INIT) -> POLICY_RUN | "
            "[B / SELECT / L2+B] -> DAMPING\n"
            "  Keyboard: [s] -> MOVE_TO_INIT | [r] -> POLICY_RUN | [d] -> DAMPING | [q] -> QUIT\n"
            "  State is currently PASSIVE. Ensure gantry/harness is ready before pressing START.\n"
        )

        while not shutdown_requested:
            loop_t0 = time.perf_counter()
            now = time.monotonic()
            snap = bridge.get_state()
            if snap is None:
                time.sleep(engine.policy_dt)
                continue

            remote.update(snap.wireless_remote)
            keys = keyboard.poll()

            # Immediate quit key -> exit into finally (damping).
            if "q" in keys:
                print("[FSM] Quit requested -> DAMPING")
                break

            # Global emergency triggers (always highest priority).
            estop_remote = (
                remote.combo_pressed(KeyMap.L2, KeyMap.B)
                or remote.rising_edge(KeyMap.select)
                or remote.rising_edge(KeyMap.B)
            )
            estop_key = "d" in keys
            state_stale = (now - snap.recv_time) > args.watchdog_s

            if estop_remote or estop_key or (state_stale and state in (FSMState.MOVE_TO_INIT, FSMState.HOLD_INIT, FSMState.POLICY_RUN)):
                if state != FSMState.DAMPING:
                    reason = "WATCHDOG" if state_stale else "ESTOP"
                    print(f"[FSM] {reason} triggered -> DAMPING (kd={args.damping_kd})")
                    state = FSMState.DAMPING
                    bridge.set_damping(kd=args.damping_kd)

            # FSM transitions & execution.
            if state in (FSMState.PASSIVE, FSMState.DAMPING):
                if remote.rising_edge(KeyMap.start) or ("s" in keys):
                    move_start_q = snap.q_sdk.copy()
                    move_start_t = now
                    state = FSMState.MOVE_TO_INIT
                    print(f"[FSM] -> MOVE_TO_INIT ({args.init_target}, {args.init_duration:.1f}s)")
                elif state == FSMState.PASSIVE:
                    bridge.set_passive()
                else:
                    bridge.set_damping(kd=args.damping_kd)

            elif state == FSMState.MOVE_TO_INIT:
                alpha = min(1.0, (now - move_start_t) / max(args.init_duration, 0.1))
                # Smooth cosine ease-in-out interpolation (zero velocity at endpoints).
                smooth = 0.5 * (1.0 - float(np.cos(np.pi * alpha)))
                q_cmd = (1.0 - smooth) * move_start_q + smooth * init_pose_sdk
                bridge.set_position_command(q_cmd, kp_sdk, kd_sdk)
                logger.record(now - run_t0, state.value, -1, snap.q_sdk, snap.dq_sdk, snap.quat_wxyz, snap.gyro_pelvis, zeros29, q_cmd, 0.0, 0.0)
                if alpha >= 1.0:
                    state = FSMState.HOLD_INIT
                    print("[FSM] -> HOLD_INIT. Press [A] (or 'r') when balanced to start POLICY_RUN.")

            elif state == FSMState.HOLD_INIT:
                bridge.set_position_command(init_pose_sdk, kp_sdk, kd_sdk)
                if tick % 25 == 0:
                    r_imu = quat_wxyz_to_mat(snap.quat_wxyz)
                    tilt = float(np.degrees(np.arccos(np.clip(r_imu[2, 2], -1.0, 1.0))))
                    q_err = float(np.max(np.abs(snap.q_sdk - init_pose_sdk)))
                    print(f"[HOLD_INIT] tilt={tilt:4.1f}deg | max|q-q_init|={q_err:.3f} rad (press [A] or 'r' to start)")
                if remote.rising_edge(KeyMap.A) or ("r" in keys):
                    engine.reset(snap.q_sdk, snap.dq_sdk, snap.quat_wxyz, snap.gyro_pelvis, start_frame=0)
                    state = FSMState.POLICY_RUN
                    print(f"[FSM] -> POLICY_RUN (clip={clip.clip_id}, frames={clip.num_frames})")

            elif state == FSMState.POLICY_RUN:
                if not (np.isfinite(snap.q_sdk).all() and np.isfinite(snap.dq_sdk).all() and np.isfinite(snap.quat_wxyz).all()):
                    print("[SAFETY] Non-finite sensor reading -> DAMPING")
                    state = FSMState.DAMPING
                    bridge.set_damping(kd=args.damping_kd)
                else:
                    try:
                        out = engine.step(snap.q_sdk, snap.dq_sdk, snap.quat_wxyz, snap.gyro_pelvis)
                    except Exception as exc:
                        print(f"[SAFETY] Policy inference error ({exc}) -> DAMPING")
                        state = FSMState.DAMPING
                        bridge.set_damping(kd=args.damping_kd)
                    else:
                        if out.tilt_deg > args.max_tilt_deg:
                            print(f"[SAFETY] Tilt {out.tilt_deg:.1f}deg > {args.max_tilt_deg:.1f}deg -> DAMPING")
                            state = FSMState.DAMPING
                            bridge.set_damping(kd=args.damping_kd)
                        else:
                            bridge.set_position_command(out.target_q_sdk, kp_sdk, kd_sdk)
                            logger.record(
                                now - run_t0,
                                state.value,
                                out.frame,
                                snap.q_sdk,
                                snap.dq_sdk,
                                snap.quat_wxyz,
                                snap.gyro_pelvis,
                                out.action_policy,
                                out.target_q_sdk,
                                out.inference_ms,
                                out.tilt_deg,
                            )
                            if tick % 25 == 0:
                                print(
                                    f"[POLICY] frame={out.frame:4d}/{clip.num_frames} | "
                                    f"infer={out.inference_ms:4.2f}ms | tilt={out.tilt_deg:4.1f}deg"
                                )
                            if out.clip_finished:
                                print("[FSM] Clip finished (end_mode=stop) -> DAMPING")
                                state = FSMState.DAMPING
                                bridge.set_damping(kd=args.damping_kd)

            tick += 1
            sleep_s = engine.policy_dt - (time.perf_counter() - loop_t0)
            if sleep_s > 0.0:
                time.sleep(sleep_s)

    finally:
        keyboard.stop()
        bridge.close(damping_kd=args.damping_kd)
        saved = logger.save(clip.clip_id)
        if saved is not None:
            print(f"[LOG] Saved telemetry to {saved}")
        print("[EXIT] Robot set to DAMPING and DDS bridge closed.")


if __name__ == "__main__":
    main()
