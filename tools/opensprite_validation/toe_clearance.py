"""Compare front-edge scuff and touchdown loads at the 500 Hz MuJoCo physics rate."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from opensprite_control import Controller


def ramp():
    """Accelerate, cruise, turn, brake and settle with the Jetson Xbox rate limits."""
    command = np.zeros(3)
    schedule = [(3, 0, 0), (11, .7, 0), (6, .4, -.5), (7, .4, .5), (7, 0, 0)]
    for seconds, forward, yaw in schedule:
        for _ in range(seconds * 50):
            rates = np.array([.10 if forward > command[0] else .175, 0, .20])
            command += np.clip([forward, 0, yaw] - command, -.02 * rates, .02 * rates)
            yield command.copy()


class FootProbe(Controller):
    def __init__(self, package):
        super().__init__(package)
        self.feet = [self.model.geom(f"robot/{side}_foot_collision").id for side in ("left", "right")]
        self.floor = self.model.geom("terrain").id
        self.size = self.model.geom_size[self.feet]
        self.dt = self.model.opt.timestep
        self.record = False

    def advance_physics(self):
        if not self.record:
            return super().advance_physics()
        d = self.data
        wrench = np.empty(6)
        for _ in range(10):
            mujoco.mj_step(self.model, d)
            # Positions and contacts refer to the same pre-integration state.
            center = d.geom_xpos[self.feet]
            rot = d.geom_xmat[self.feet].reshape(2, 3, 3)
            normal = np.zeros(2)
            front = np.zeros(2)
            for i, c in enumerate(d.contact):
                if self.floor not in c.geom:
                    continue
                foot = c.geom2 if c.geom1 == self.floor else c.geom1
                if foot not in self.feet:
                    continue
                k = self.feet.index(foot)
                mujoco.mj_contactForce(self.model, d, i, wrench)
                normal[k] += wrench[0]
                if (c.pos - center[k]) @ rot[k, :, 0] > 0.8 * self.size[k, 0]:
                    front[k] += wrench[0]
            self.samples.append((center, rot, normal, front))

    def measure(self, cmd, seed):
        self.reset()
        self.record = False
        self.samples = []
        if seed:
            rng = np.random.default_rng(seed)
            self.data.qpos[7:] += rng.uniform(-.025, .025, 31)
            self.data.qvel[:2] = rng.uniform(-.04, .04, 2)
            self.data.qvel[3:6] = rng.uniform(-.04, .04, 3)
            mujoco.mj_forward(self.model, self.data)
            self.history[:] = self.observation()
        velocities = []
        commands = ramp() if cmd == "ramp" else [cmd] * 600
        for tick, target in enumerate(commands):
            self.record = tick >= 150
            measured, fallen = self.step(target)
            if fallen:
                return dict(fallen=True, tick=tick)
            if self.record:
                velocities.append(measured)
        center, rot, normal, front = map(np.asarray, zip(*self.samples))
        x, y, z = self.size.T
        toe = center + rot[..., 0] * x[:, None] - rot[..., 2] * z[:, None]
        height = toe[..., 2] - y * np.abs(rot[..., 2, 1])
        sole = height - 2 * x * np.maximum(rot[..., 2, 0], 0)
        speed = np.linalg.norm(np.gradient(toe[..., :2], self.dt, axis=0), axis=-1)
        moving = speed > .25
        # Integrate only fast tangential travel with actual front-edge load.
        scuff = np.sum(speed * moving * (front > 1), axis=0) * self.dt
        down = -np.gradient(sole, self.dt, axis=0)
        peaks, approach = [], []
        for side in range(2):
            load = normal[:, side]
            for t in np.flatnonzero((load[1:] >= 20) & (load[:-1] < 20)) + 1:
                # Require 60 ms unloaded before the rising edge. Include heel-to-toe transfer.
                if t < 30 or t + 50 > len(load) or load[t-30:t].max() >= 20:
                    continue
                peaks.append(load[t:t+50].max())
                approach.append(down[t-15:t+1, side].max())
        velocity = np.mean(velocities, axis=0)
        distance = np.linalg.norm(np.asarray(velocities)[:, :2], axis=1).sum() * .02
        return dict(fallen=False, velocity=velocity.tolist(), distance_m=distance,
                    final_second_velocity=np.mean(velocities[-50:], axis=0).tolist(),
                    scuff_mm_by_side=(1000 * scuff).tolist(), moving_samples=int(moving.sum()),
                    near_samples=int((moving & (height < .002)).sum()),
                    moving_clearance_median_mm=float(np.median(height[moving])*1000) if moving.any() else None,
                    landing_peaks_N=peaks, landing_approach_mps=approach)


def evaluate(case):
    package, cmd = case
    sim = FootProbe(package)
    rows = [sim.measure(cmd, seed) for seed in range(4)]
    result = dict(command=cmd, trials=rows, falls=sum(r["fallen"] for r in rows))
    if result["falls"]:
        return result
    forces = [v for r in rows for v in r["landing_peaks_N"]]
    speeds = [v for r in rows for v in r["landing_approach_mps"]]
    moving = sum(r["moving_samples"] for r in rows)
    distance = sum(r["distance_m"] for r in rows)
    result.update(
        velocity=np.mean([r["velocity"] for r in rows], 0).tolist(),
        scuff_mm_per_m=sum(sum(r["scuff_mm_by_side"]) for r in rows)/distance if distance > .1 else None,
        near_fraction=sum(r["near_samples"] for r in rows)/moving if moving else None,
        touchdowns=len(forces),
        landing_peak_p90_N=float(np.percentile(forces, 90)) if forces else None,
        approach_p90_mps=float(np.percentile(speeds, 90)) if speeds else None,
    )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    commands = [[v, 0, 0] for v in (.20, .25, .30, .35, .4, .5, .6, .7)]
    commands += [[.4, 0, yaw] for yaw in (-.5, .5)] + [[.4, y, 0] for y in (-.2, .2)] + ["ramp"]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(evaluate, [(args.package, cmd) for cmd in commands]))
    report = dict(policy_sha256=json.loads((args.package/"contract.json").read_text())["policy_onnx_sha256"],
                  mujoco=mujoco.__version__, constant_s=12, ramp_s=34, warmup_s=3, cases=results)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    for case in results:
        print({k: v for k, v in case.items() if k != "trials"})
