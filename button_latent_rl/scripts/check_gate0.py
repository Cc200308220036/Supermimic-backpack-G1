"""运行第一批完整的并行仿真验收。"""

import json
import math
from pathlib import Path

import torch
import warp as wp
from mjlab.utils.lab_api.math import matrix_from_quat

from env.latent_decoder_action import LatentDecoderAction, load_actor, standing_goal
from env.wall_button_scene import (
    HOLD_S,
    RELEASE,
    STIFFNESS,
    TRAVEL,
    TRIGGER,
    WallButtonScene,
)


def decoder_errors(sensor):
    device = sensor.device
    action = LatentDecoderAction(1, device)
    identity = torch.eye(3, device=device)[None]
    action.reset(sensor, identity)
    raw = action(sensor, torch.zeros_like(action.smooth), identity)
    actor = load_actor().to(device)
    history = action.history
    reference = actor.forward_task("motion", history, standing_goal().to(device))
    first_error = (raw - reference).abs().max()
    angle = 0.12
    c, s = math.cos(angle), math.sin(angle)
    pitch = sensor.new_tensor([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])[None]
    raw = action(sensor, torch.zeros_like(action.smooth), pitch)
    goal = standing_goal().to(device)
    goal[:, 580:] = sensor.new_tensor([c, 0.0, 0.0, 1.0, s, 0.0]).repeat(10)
    reference = actor.forward_task("motion", action.history, goal)
    # 同时覆盖非零残差和各帧不同的输入，以检出顺序错误。
    varied = history + torch.linspace(-0.2, 0.2, 930, device=device).reshape(1, 10, 93)
    z = torch.linspace(-0.8, 0.8, 32, device=device)[None]
    diff = action.decode(varied, z) - actor._decode(z, varied)
    return {
        "motion_max_error": torch.maximum(
            first_error, (raw - reference).abs().max()
        ).item(),
        "decoder_max_error": diff.abs().max().item(),
    }


def physical_probe():
    s = WallButtonScene(3)
    s.stand()
    d = s.data
    start = d.qpos[:].clone()
    hand = s.hand_geom
    axis = d.geom_xmat[0, hand, :, 2]
    tip = d.geom_xpos[0, hand] + axis.sign()[0] * axis * s.model.geom_size[hand, 1]
    tip[0] += s.model.geom_size[hand, 0]
    faces = tip.repeat(3, 1)
    # 世界 0 的右手在键面内 12 mm，世界 1 用背包轻压背后的墙，世界 2 完全分离。
    faces[0, 0] -= 0.012
    bag = s.model.geom("robot/backpack_collision")
    half_size = torch.as_tensor(bag.size, device=s.device, dtype=faces.dtype)
    back_x = d.geom_xpos[1, bag.id, 0] - d.geom_xmat[1, bag.id, 0].abs() @ half_size
    faces[1] = torch.tensor([0.0, 0.45, 1.1], device=s.device)
    faces[1, 0] = back_x + 0.002 + 0.060
    faces[2] = torch.tensor([0.55, 0.18, 1.24], device=s.device)
    yaw = torch.tensor([0.0, math.pi, 0.20], device=s.device)
    s.place(faces, yaw)
    s.sim.forward()
    placed = d.geom_xpos[:, s.model.geom("button_cap").id]
    normal = torch.stack((yaw.cos(), yaw.sin(), torch.zeros_like(yaw)), 1)
    torch.testing.assert_close(placed, faces + 0.005 * normal)
    torch.testing.assert_close(
        d.geom_xpos[:, s.model.geom("wall_geom").id, 2], torch.full_like(yaw, 0.9)
    )
    # 固定位姿压头试验。每步只复位机器人自由度，让键帽自由积分。
    held = []
    peak_bad = 0.0
    for step in range(100):
        d.qpos[:, : s.slide] = start[:, : s.slide]
        d.qvel[:, : s.model.joint("button_slide").dofadr.item()] = 0.0
        s.sim.step()
        forces = s.contact_forces()
        peak_bad = max(peak_bad, forces[1, 1].item())
        if step >= 100 - round(HOLD_S / 0.005):
            held.append(d.qpos[0, s.slide].item())
    pair = wp.to_torch(s.sim.wp_data.contact.geom)
    world = wp.to_torch(s.sim.wp_data.contact.worldid)
    count = int(wp.to_torch(s.sim.wp_data.nacon)[0])
    wall_pairs = pair[:count][world[:count] == 1]
    wall_id = s.model.geom("wall_geom").id
    assert ((wall_pairs == wall_id).any(1) & (wall_pairs == bag.id).any(1)).any().item()
    q = held[-1]
    result = dict(
        travel_m=q,
        held_min_m=min(held),
        hand_button_n=forces[0, 0].item(),
        spring_n=STIFFNESS * q,
        bad_wall_peak_n=peak_bad,
        isolated_force_n=forces[2].abs().max().item(),
        isolated_travel_m=d.qpos[2, s.slide].item(),
    )
    s.place(faces[2:], yaw[2:], [0])
    for _ in range(100):
        d.qpos[:, : s.slide] = start[:, : s.slide]
        d.qvel[:, : s.model.joint("button_slide").dofadr.item()] = 0.0
        s.sim.step()
    result["released_m"] = d.qpos[0, s.slide].item()
    return result


def valid_contact(p):
    return (
        TRIGGER <= p["held_min_m"] <= p["travel_m"] + 1e-6
        and p["travel_m"] <= TRAVEL
        and abs(p["hand_button_n"] - p["spring_n"]) < 0.15
        and p["bad_wall_peak_n"] > 0.0
        and p["isolated_force_n"] == 0
        and abs(p["isolated_travel_m"]) < 1e-6
        and abs(p["released_m"]) <= RELEASE
    )


def standing_trial(worlds):
    s = WallButtonScene(worlds)
    s.stand()
    d = s.data
    span = torch.linspace(0.0, 1.0, worlds, device=s.device)
    s.place(
        torch.stack((3.0 + 0.12 * span, -0.25 + 0.45 * span, 0.55 + 0.75 * span), 1),
        (0.5 - span) * 0.4,
    )
    s.sim.forward()
    decoder = LatentDecoderAction(worlds, s.device)
    decoder.reset(s.sensor(), matrix_from_quat(d.qpos[:, 3:7]))
    residual = torch.zeros_like(decoder.smooth)
    alive = torch.ones(worlds, device=s.device, dtype=torch.bool)
    min_height = d.qpos[:, 2].clone()
    min_up = torch.ones_like(min_height)
    feet = [s.model.site("robot/" + side + "_foot").id for side in ("left", "right")]
    feet_start = d.site_xpos[:, feet, :2].clone()
    foot_drift = torch.zeros_like(min_height)
    touched = torch.zeros_like(alive)
    for _ in range(250):
        s.command(decoder(s.sensor(), residual, matrix_from_quat(d.qpos[:, 3:7])))
        for _ in range(4):
            s.sim.step()
            touched |= (s.contact_forces() > 0).any(1)
            h = d.qpos[:, 2]
            up = d.xmat[:, [s.torso, s.pelvis], 2, 2].amin(dim=1)
            alive &= (
                (h >= 0.36)
                & (up >= math.cos(math.radians(35)))
                & torch.isfinite(d.qvel[:]).all(1)
            )
            drift = (d.site_xpos[:, feet, :2] - feet_start).norm(dim=-1).amax(1)
            foot_drift = torch.maximum(foot_drift, drift)
            min_height = torch.minimum(min_height, h)
            min_up = torch.minimum(min_up, up)
    torch.testing.assert_close(
        d.time[:], torch.full_like(d.time[:], 5.0), atol=0.0001, rtol=0.0
    )
    return dict(
        worlds=worlds,
        survivors=alive.sum().item(),
        seconds=d.time[0].item(),
        worlds_touching_wall_or_cap=touched.sum().item(),
        max_foot_xy_m=foot_drift.max().item(),
        min_height_m=min_height.min().item(),
        max_tilt_deg=min_up.min().clamp(-1.0, 1.0).acos().rad2deg().item(),
    )


@torch.no_grad()
def main():
    wp.init()
    with torch.cuda.stream(wp.stream_to_torch(wp.get_stream("cuda:0"))):
        s = WallButtonScene(1)
        s.stand()
        parity = decoder_errors(s.sensor())
        del s
        contact = physical_probe()
        standing = standing_trial(2048)
    result = dict(
        device=torch.cuda.get_device_name(),
        **parity,
        contact=contact,
        standing=standing,
    )
    result["passed"] = (
        standing["survivors"] == 2048
        and standing["worlds_touching_wall_or_cap"] == 0
        and max(parity.values()) < 1e-6
        and valid_contact(contact)
    )
    report = Path(__file__).resolve().parents[1] / "runs/gate0.json"
    report.parent.mkdir(exist_ok=True)
    report.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(report.read_text())
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
