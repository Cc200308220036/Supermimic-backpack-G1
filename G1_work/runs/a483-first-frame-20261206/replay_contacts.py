"""用真机初态回放 A483，对照足底接触与抬脚。"""

import json

import mujoco
import numpy as np

from replay_balance_factors import OUT, a483, hold, prepare, scene, with_physics
from run import FOOT_FRICTION


MIN_LOAD_N = 10
MIN_AIR_CLEARANCE_MM = 3
MIN_AIR_TIME_S = 0.06


class FootContacts:
    def __init__(self, controller, feet, ground):
        self.model = model = controller.model
        self.feet = feet
        self.ground, = ground
        self.soles = [sorted(geoms) for geoms in controller.foot_geoms]
        self.side_by_geom = {geom: side for side, geoms in enumerate(self.soles) for geom in geoms}
        assert model.geom_type[self.ground] == mujoco.mjtGeom.mjGEOM_PLANE
        np.testing.assert_array_equal(model.geom_type[list(self.side_by_geom)], mujoco.mjtGeom.mjGEOM_CAPSULE)
        self.samples = []
        self.coefficients = set()

    def sample(self, data):
        model = self.model
        feet = data.site_xpos[self.feet].copy()
        loads = np.zeros(2)
        weighted_speed = np.zeros(2)
        velocity = np.empty((2, 6))
        wrench = np.empty(6)
        for side, site in enumerate(self.feet):
            mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_SITE, site, velocity[side], 0)
        for index, contact in enumerate(data.contact):
            if contact.geom1 == self.ground:
                side = self.side_by_geom.get(contact.geom2)
            elif contact.geom2 == self.ground:
                side = self.side_by_geom.get(contact.geom1)
            else:
                continue
            if side is None:
                continue
            mujoco.mj_contactForce(model, data, index, wrench)
            load = wrench[0]
            if load <= 0:
                continue
            self.coefficients.add(round(float(contact.friction[0]), 9))
            material_v = velocity[side, 3:] + np.cross(velocity[side, :3], contact.pos - feet[side])
            normal = contact.frame[:3]
            tangent = material_v - (material_v @ normal) * normal
            loads[side] += load
            weighted_speed[side] += load * np.linalg.norm(tangent)
        speed = np.divide(weighted_speed, loads, out=np.zeros(2), where=loads >= MIN_LOAD_N)
        heights = [
            min(data.geom_xpos[g, 2] - model.geom_size[g, 0] - abs(data.geom_xmat[g, 8]) * model.geom_size[g, 1]
                for g in geoms) - data.geom_xpos[self.ground, 2]
            for geoms in self.soles
        ]
        self.samples.append(np.column_stack((1000 * feet[:, :2], loads, 1000 * np.asarray(heights), 1000 * speed)))


def summarize(samples, dt):
    xy, loads, clearances, speeds = samples[:, :, :2], samples[:, :, 2], samples[:, :, 3], samples[:, :, 4]
    airborne = (loads < MIN_LOAD_N) & (clearances >= MIN_AIR_CLEARANCE_MM)
    relative = xy[:, 0] - xy[:, 1]
    steps = []
    for side, label in enumerate(("left", "right")):
        edges = np.flatnonzero(np.diff(np.r_[False, airborne[:, side], False]))
        for first, after in edges.reshape(-1, 2):
            if (after - first) * dt + 1e-9 < MIN_AIR_TIME_S:
                continue
            landing = min(after, len(xy) - 1)
            steps.append(dict(foot=label, from_s=first * dt, to_s=after * dt,
                              horizontal_change_mm=np.linalg.norm(xy[landing, side] - xy[first, side])))
    return dict(relative_foot_change_mm=np.linalg.norm(relative - relative[0], axis=1).max(),
                foot_site_peak_travel_mm=np.linalg.norm(xy - xy[0], axis=2).max(axis=0).tolist(),
                min_normal_load_N=loads.min(axis=0).tolist(), max_sole_clearance_mm=clearances.max(axis=0).tolist(),
                loaded_contact_path_mm=(speeds[:-1].sum(axis=0) * dt).tolist(),
                both_feet_loaded_fraction=(loads >= MIN_LOAD_N).all(axis=1).mean(), airborne_intervals=steps)


def main():
    source = OUT / "hardware-195109.npz"
    with np.load(source, allow_pickle=False) as saved:
        capture = dict(saved)
    np.testing.assert_array_equal(capture["joint_names"], a483.NAMES)
    _, controller, feet, _, _ = scene.build_scene()
    ground = controller.ground_geoms
    soles = set.union(*controller.foot_geoms)
    results = []
    traces = {}
    for friction, noslip in ((0.6, 10), (FOOT_FRICTION, 10), (FOOT_FRICTION, 0)):
        label = f"friction_{friction}_noslip_{noslip}"
        offset = np.zeros(3)
        branch = with_physics(controller, friction, offset, noslip, ground, soles)
        action = FootContacts(branch, feet, ground)
        start = prepare(capture, branch, feet, sample_contacts=action.sample)
        held = FootContacts(branch, feet, ground)
        result, motion = hold(label, friction, offset, branch, feet, start, ground, soles, sample_contacts=held.sample)
        dt = start[0].package.dt
        action_samples, hold_samples = np.asarray(action.samples), np.asarray(held.samples)
        np.testing.assert_array_equal(sorted(action.coefficients | held.coefficients), [friction])
        result.update(action_frames=len(action_samples), action_contacts=summarize(np.vstack((action_samples, hold_samples[:1])), dt),
                      hold_contacts=summarize(hold_samples, dt))
        np.testing.assert_allclose(result["hold_contacts"]["relative_foot_change_mm"], motion[:, 1].max())
        results.append(result)
        traces[f"{label}_action"] = action_samples
        traces[f"{label}_hold"] = hold_samples
        print(json.dumps(result, ensure_ascii=False, allow_nan=False), flush=True)

    destination = OUT.parent / "balance-factors"
    report = dict(hardware_run=capture["run"].item(), nominal_foot_friction=FOOT_FRICTION, period_s=dt,
                  airborne_min_clearance_mm=MIN_AIR_CLEARANCE_MM, airborne_min_duration_s=MIN_AIR_TIME_S,
                  min_loaded_force_N=MIN_LOAD_N, results=results)
    destination.mkdir(exist_ok=True)
    (destination / "contact-replay.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    np.savez_compressed(destination / "contact-replay.npz", **traces,
                        feet=["left", "right"], columns=["world_x_mm", "world_y_mm", "normal_load_N",
                                                         "sole_clearance_mm", "loaded_contact_speed_mm_s"])


if __name__ == "__main__":
    main()
