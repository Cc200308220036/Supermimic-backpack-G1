"""Inspect the backpack G1 without a policy; run with plain python on macOS."""

import argparse
from pathlib import Path

import mujoco


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Validate without a window")
    parser.add_argument("--physics", action="store_true", help="Run uncontrolled physics")
    args = parser.parse_args()
    scene = Path(__file__).resolve().parent / "xmls" / "scene_preview.xml"
    model = mujoco.MjModel.from_xml_path(str(scene))
    data = mujoco.MjData(model)

    # A comfortable display pose, not a balancing controller.
    for i in range(model.njnt):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, i) or ""
        angle = None
        for suffix, value in (("hip_pitch_joint", -0.312), ("knee_joint", 0.669),
                              ("ankle_pitch_joint", -0.363), ("elbow_joint", 0.6),
                              ("shoulder_pitch_joint", 0.2)):
            if name.endswith(suffix):
                angle = value
        if name == "left_shoulder_roll_joint":
            angle = 0.2
        elif name == "right_shoulder_roll_joint":
            angle = -0.2
        if angle is not None:
            data.qpos[model.jnt_qposadr[i]] = angle

    mujoco.mj_forward(model, data)
    foot_bottoms = []
    for i in range(model.ngeom):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, i) or ""
        if "_foot" in name and name.endswith("_collision"):
            if model.geom_type[i] != mujoco.mjtGeom.mjGEOM_CAPSULE:
                raise ValueError(f"Expected capsule foot geometry: {name}")
            axis_z = data.geom_xmat[i].reshape(3, 3)[2, 2]
            extent = model.geom_size[i, 0] + abs(axis_z) * model.geom_size[i, 1]
            foot_bottoms.append(data.geom_xpos[i, 2] - extent)
    if not foot_bottoms:
        raise ValueError("No foot collision geometry found")
    data.qpos[2] += 0.002 - min(foot_bottoms)
    mujoco.mj_forward(model, data)

    print(f"Scene: {scene}", flush=True)
    print(f"nq={model.nq}, nv={model.nv}, actuators={model.nu}, "
          f"mass={model.body_mass.sum():.5f} kg", flush=True)
    print("Uncontrolled physics" if args.physics else "Static preview (gravity and constraints disabled)",
          flush=True)
    if args.check:
        return

    from mujoco import viewer as mj_viewer

    pelvis = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
    model.stat.center[:] = data.xpos[pelvis]
    model.stat.extent = 1.25
    model.vis.global_.azimuth = 135
    model.vis.global_.elevation = -15
    if not args.physics:
        # A display-only mode: with zero velocity and no gravity/constraint
        # forces this unactuated model holds its pose as the viewer steps.
        model.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_GRAVITY)
        model.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_CONSTRAINT)
        mujoco.mj_forward(model, data)
    mj_viewer.launch(model, data)


if __name__ == "__main__":
    main()
