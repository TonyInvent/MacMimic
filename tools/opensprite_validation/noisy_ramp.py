"""Measure scuff and landing force on the Xbox ramp with training-range sensor noise."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np

from robustness import NOISE, PACKAGES, POLICIES, RAMP
from opensprite_validation.toe_clearance import FootProbe


class NoisyProbe(FootProbe):
    noise = None

    def observation(self):
        obs = super().observation()
        if self.noise is not None:
            obs += self.noise[round(self.data.time / .02)]
        return obs

    def run(self, seed):
        # Each policy gets identical sensor errors, independent of the starting pose.
        rng = np.random.default_rng([seed, 1])
        self.noise = rng.uniform(-1., 1., (len(RAMP), len(NOISE))) * NOISE
        return self.measure("ramp", seed)


def evaluate(case):
    key, seed = case
    probe = NoisyProbe(POLICIES / PACKAGES[key])
    return key, dict(seed=seed, **probe.run(seed))


def summarize(rows):
    data = dict(trials=rows, falls=sum(row["fallen"] for row in rows))
    if not data["falls"]:
        scuff = sum(sum(row["scuff_mm_by_side"]) for row in rows)
        data["scuff_mm_per_m"] = scuff / sum(row["distance_m"] for row in rows)
        peaks = [value for row in rows for value in row["landing_peaks_N"]]
        data["landing_peak_p90_N"] = float(np.percentile(peaks, 90))
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    trials = {key: [] for key in PACKAGES}
    with ProcessPoolExecutor(args.workers) as pool:
        for key, result in pool.map(evaluate, [(key, seed) for seed in range(400, 408) for key in PACKAGES]):
            trials[key].append(result)
    hashes = {key: hashlib.sha256((POLICIES / p / "policy.onnx").read_bytes()).hexdigest()
              for key, p in PACKAGES.items()}
    report = dict(onnx=hashes, mujoco=mujoco.__version__, noise_amplitudes=NOISE.tolist(),
                  results={key: summarize(rows) for key, rows in trials.items()})
    with args.out.open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
