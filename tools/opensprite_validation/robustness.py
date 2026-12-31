"""Matched MuJoCo stress tests for OpenSprite Xbox ONNX actors."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import sys

import mujoco
import numpy as np
import onnxruntime as ort

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from opensprite_control import Controller, robot
from opensprite_validation.toe_clearance import ramp

POLICIES = Path(__file__).resolve().parents[2] / "policies"
PACKAGES = {"base": "opensprite-velocity-100k", "v1": "opensprite-velocity-clearance-v1",
            "v2": "opensprite-velocity-clearance-v2"}
COMMANDS = {
    "slow": (.2, 0, 0), "walk": (.4, 0, 0), "fast": (.7, 0, 0),
    "right": (.4, 0, -.5), "left": (.4, 0, .5),
    "diag_right": (.4, -.2, 0), "diag_left": (.4, .2, 0),
}
DIRECTIONS = {"front": (1, 0), "back": (-1, 0), "left": (0, 1), "right": (0, -1)}
RAMP = tuple(ramp())
STRESSES = {
    "nominal": {}, "mu_035": {"mu": .35}, "mu_055": {"mu": .55}, "mu_120": {"mu": 1.2},
    "noise": {"noise": 1}, "noise_2x": {"noise": 2},
    "gain_085": {"gain": .85}, "gain_115": {"gain": 1.15},
    "delay_6ms": {"lag": 3}, "delay_10ms": {"lag": 5},
    "delay_14ms": {"lag": 7}, "delay_20ms": {"lag": 10},
    "combined": {"mu": .55, "noise": 1, "lag": 5, "gain": .9},
}
NOISE = np.repeat([robot.NOISE["joint_pos"], robot.NOISE["joint_vel"], 0,
                   robot.NOISE["ang_vel"], robot.NOISE["gravity"]], [31, 31, 31, 3, 3])


class StressController(Controller):
    noise = None

    def __init__(self, package):
        super().__init__(package)
        self.own_session = self.session
        self.gains = self.model.actuator_gainprm.copy()
        self.bias = self.model.actuator_biasprm.copy()
        self.friction = self.model.geom_friction.copy()
        self.torso = self.model.body("robot/waist_yaw_link").id
        self.ankles = [robot.JOINT_NAMES.index(f"{side}_ankle_pitch_joint") for side in ("left", "right")]

    def observation(self):
        obs = super().observation()
        if self.noise is not None:
            obs += self.noise[self.tick]
        return obs

    def advance_physics(self):
        # Hold the previous target for part or all of one 20 ms policy tick.
        if not self.lag:
            return super().advance_physics()
        current = self.data.ctrl.copy()
        self.data.ctrl[:] = self.last_target
        mujoco.mj_step(self.model, self.data, nstep=self.lag)
        self.last_target = current
        self.data.ctrl[:] = current
        if self.lag < 10:
            mujoco.mj_step(self.model, self.data, nstep=10 - self.lag)

    def trial(self, command, seed, onset, *, mu=None, noise=0, gain=1., lag=0, force=0,
              direction=None, warmup=None):
        rng = np.random.default_rng(seed)
        m, d = self.model, self.data
        m.geom_friction[:] = self.friction
        if mu is not None:
            # MuJoCo combines ground and sole friction using the larger value.
            m.geom_friction[:, 0] = mu
        m.actuator_gainprm[:] = self.gains * gain
        m.actuator_biasprm[:] = self.bias * gain
        self.noise = None
        self.lag = lag
        self.reset()
        self.session = actors[warmup].own_session if warmup else self.own_session
        self.onset_state = None
        self.last_target = d.ctrl.copy()
        d.qpos[7:] += rng.uniform(-.025, .025, 31)
        d.qvel[:2] = rng.uniform(-.04, .04, 2)
        d.qvel[3:6] = rng.uniform(-.04, .04, 3)
        mujoco.mj_forward(m, d)
        total = len(RAMP) if command is None else onset + 6 + 150
        if noise:
            self.noise = rng.uniform(-1., 1., (total, 99)) * NOISE * noise
        self.tick = 0
        self.history[:] = self.observation()
        samples = []
        lowest_up = 1.
        peak_ankle = 0.
        for tick in range(total):
            self.tick = tick
            if force and tick == onset:
                if warmup:
                    # Check that all continuations start with identical physics and observations.
                    spec = mujoco.mjtState.mjSTATE_INTEGRATION
                    state = np.empty(mujoco.mj_stateSize(m, spec))
                    mujoco.mj_getState(m, d, state, spec)
                    self.onset_state = (state.tobytes(), self.history.tobytes(), self.prev.tobytes())
                    self.session = self.own_session
                # Fix the impulse direction in the world using heading at onset.
                heading = d.xmat[self.root].reshape(3, 3)[:2, 0]
                c, s = heading / np.linalg.norm(heading)
                d.xfrc_applied[self.torso, :2] = force * np.array([[c, -s], [s, c]]) @ DIRECTIONS[direction]
            if tick == onset + 6:
                d.xfrc_applied[self.torso] = 0
            target = RAMP[tick] if command is None else command
            velocity, fallen = self.step(target)
            if fallen or not np.isfinite(d.qpos).all() or d.time < .02 * (tick + 1) - .001:
                return {"fall": True, "tick": tick}
            if tick >= onset:
                lowest_up = min(lowest_up, d.xmat[self.root, 8])
                peak_ankle = max(peak_ankle, float(np.max(np.abs(d.actuator_force[self.ankles]))))
                samples.append(velocity)
        error = np.mean(samples[-50:], axis=0) - target
        return dict(fall=False, tilt_deg=float(np.degrees(np.arccos(np.clip(lowest_up, -1, 1)))),
                    ankle_Nm=peak_ankle, planar_error=float(np.linalg.norm(error[:2])),
                    yaw_error=float(abs(error[2])))


def init(versions=("base", "v1")):
    global actors
    actors = {name: StressController(POLICIES / PACKAGES[name]) for name in versions}


def evaluate(case):
    command, stress, seed, onset, params = case
    result = dict(command=command, stress=stress, seed=seed, onset=onset, **params)
    for name, actor in actors.items():
        target = None if command == "ramp" else COMMANDS[command]
        result[name] = actor.trial(target, seed, onset, **params)
    if "warmup" in params:
        state = actors[params["warmup"]].onset_state
        if state is None or any(a.onset_state != state for a in actors.values()):
            raise RuntimeError("Recovery comparison requires identical pre-push states")
        result["matched_state"] = True
    return result


def cases(suite, seeds, start, warmup="v1"):
    for j in range(seeds):
        seed = start + j
        onset = 150 + int((j + .5) * 50 / seeds)
        if suite == "ramp":
            for name in ("nominal", "mu_035", "noise_2x", "delay_20ms", "combined"):
                yield "ramp", name, seed, 0, STRESSES[name]
            continue
        for cmd in COMMANDS:
            if suite == "stress":
                for name, params in STRESSES.items():
                    yield cmd, name, seed, onset, params
            else:
                forces, extras = {
                    "push": ((20, 40, 60, 80), {}),
                    "strong": ((120, 160, 200, 240), {}),
                    "recovery": ((200, 240), {"warmup": warmup}),
                    "mixed": ((120, 160), STRESSES["combined"]),
                }[suite]
                for direction in DIRECTIONS:
                    for force in forces:
                        name = suite if suite in ("recovery", "mixed") else "push"
                        yield cmd, name, seed, onset, dict(force=force, direction=direction, **extras)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", choices=("stress", "push", "strong", "ramp", "recovery", "mixed"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seeds", type=int, default=8)
    parser.add_argument("--start", type=int, default=100)
    parser.add_argument("--versions", nargs="+", choices=PACKAGES, default=["base", "v1"])
    parser.add_argument("--warmup", choices=PACKAGES, default="v1",
                        help="Actor used before the impulse in recovery tests")
    args = parser.parse_args()
    if args.seeds < 1 or args.workers < 1 or args.start < 0:
        parser.error("Seeds and workers must be positive, start must be nonnegative")
    if args.suite == "recovery" and (args.warmup not in args.versions or len(set(args.versions)) < 2):
        parser.error("Recovery requires the warmup actor and another actor")
    hashes = {name: hashlib.sha256((POLICIES / PACKAGES[name] / "policy.onnx").read_bytes()).hexdigest()
              for name in args.versions}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as stream, ProcessPoolExecutor(
        args.workers, initializer=init, initargs=(args.versions,)
    ) as pool:
        print(json.dumps(dict(onnx=hashes, mujoco=mujoco.__version__, ort=ort.__version__,
                              commands=COMMANDS, suite=args.suite, seeds=args.seeds,
                              start=args.start)), file=stream)
        jobs = cases(args.suite, args.seeds, args.start, args.warmup)
        for row in pool.map(evaluate, jobs, chunksize=2):
            print(json.dumps(row, allow_nan=False), file=stream, flush=True)
