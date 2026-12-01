"""Compare the protected actor's native groove inference against every supplied MLX frame."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

import numpy as np


MOTIONS = {
    "standing_groove": (600, {
        "contract.json": "acef7c5faf0c5f742555ff4e2633d9e740308fb42fd9c46f2621aedc01a39dc0",
        "control_profile.json": "184ec989fd24b4bc6ea5034e6fdae796b5b9ce83ef2c884dfe4fc61d8d6987dc",
        "100k.onnx": "ad35d34d4652bb9134c54788c0bf80f9ae6a4e5e77d4ac2ff8e00a33b490e796",
        "replay_vectors.npz": "673df5e7cc3f38e84650f84f2172eca37df71ed5f288d503cc727e02d7b1c507",
    }),
    "disco_point": (1640, {
        "contract.json": "ee4d680f0c2a6c3333c845b14e0841ca51381ce9aa710c30ccf49928203c0b6a",
        "control_profile.json": "184ec989fd24b4bc6ea5034e6fdae796b5b9ce83ef2c884dfe4fc61d8d6987dc",
        "100k.onnx": "c883ae57693e48e2b55c66b461d438face2d0699a442b1d138e2aea972bc6ed7",
        "replay_vectors.npz": "3426085a37b00bf1979b67a0f28a050e7807b27e54e901d6302a5a056a0c4726",
    }),
}


def binding(package, motion="standing_groove"):
    hashes = {}
    for suffix, expected in MOTIONS[motion][1].items():
        filename = f"{motion}_{suffix}"
        data = (package / filename).read_bytes()
        if filename.endswith(".json"):
            data = data.replace(b"\r\n", b"\n")
        hashes[filename] = hashlib.sha256(data).hexdigest()
        if hashes[filename] != expected:
            raise ValueError("Standing groove fingerprint mismatch: " + filename)
    return hashes


DUPLICATE_SCHEMA = re.compile(
    r"Schema error: Trying to register schema with name [\w.]+ "
    r"\(domain: [\w.]* version: \d+\) from file (?P<location>\./onnx/defs/[\w./-]+ line \d+), "
    r"but it is already registered from file (?P=location)"
)


def run_replay(command, env):
    duplicates = 0
    skip_blank = False
    with subprocess.Popen(command, env=env, stderr=subprocess.PIPE, text=True,
                          errors="backslashreplace") as child:
        for line in child.stderr:
            if DUPLICATE_SCHEMA.fullmatch(line.rstrip("\n")):
                duplicates += 1
                skip_blank = True
                continue
            if not (skip_blank and line == "\n"):
                sys.stderr.write(line)
            skip_blank = False
    if child.returncode:
        if duplicates:
            print(f"ONNX reported {duplicates} duplicate schema registrations.", file=sys.stderr)
        raise subprocess.CalledProcessError(child.returncode, command)
    return duplicates


def check(package, actor, report, motion="standing_groove"):
    hashes = binding(package, motion)
    frames = MOTIONS[motion][0]
    replay_flag = "--replay-" + motion.replace("_", "-")
    actor = actor.resolve()
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = os.pathsep.join(filter(None, [str(actor.parent), env.get("LD_LIBRARY_PATH")]))
    with np.load(package / f"{motion}_replay_vectors.npz", allow_pickle=False) as vectors:
        obs, expected = vectors["packed_obs"], vectors["mlx_actions"]
    if obs.shape != (frames, 993) or expected.shape != (frames, 31) or not np.isfinite(obs).all():
        raise ValueError("Incomplete standing groove replay")
    with tempfile.TemporaryDirectory() as scratch:
        inputs, outputs = Path(scratch)/"packed.f32", Path(scratch)/"actions.f32"
        obs.astype("<f4").tofile(inputs)
        print(f"Replaying {motion} offline: {frames} frames with each of two history inputs.", flush=True)
        model = package / f"{motion}_100k.onnx"
        duplicates = run_replay([actor, replay_flag, model, inputs, outputs], env)
        actual = np.fromfile(outputs, dtype="<f4").reshape(frames, 31)
        contract = json.loads((package/f"{motion}_contract.json").read_text())
        defaults = np.asarray(contract["default_joint_pos"], dtype="<f8")
        states = np.zeros((frames, 71), dtype="<f8")
        states[:, :31] = obs[:,279:310].astype(np.float64) + defaults
        states[:,31:62] = obs[:,589:620]
        states[:,62:65] = obs[:,957:960]
        states[:,65:68] = obs[:,987:990]
        with inputs.open("wb") as stream:
            defaults.tofile(stream)
            np.asarray(contract["action_scale"], dtype="<f8").tofile(stream)
            states.tofile(stream)
        duplicates += run_replay([actor, replay_flag + "-feedback", model, inputs, outputs], env)
        live = np.fromfile(outputs, dtype="<f4").reshape(frames, 31)
    if duplicates:
        print(f"ONNX reported {duplicates} duplicate schema registrations at matching source locations.",
              file=sys.stderr, flush=True)
    if not all(np.isfinite(x).all() for x in (actual, live, expected)):
        raise ValueError("Nonfinite replay actions")
    np.testing.assert_allclose(actual, expected, rtol=2e-4, atol=2e-4)
    np.testing.assert_allclose(live, expected, rtol=2e-4, atol=2e-4)
    feedback_delta = np.abs(live - expected)
    delta = np.abs(actual - expected)
    frame, joint = map(int, np.unravel_index(delta.argmax(), delta.shape))
    summary = {"frames": frames, "actions_compared": int(delta.size), "max_abs_error": float(delta.max()),
               "worst_frame": frame, "worst_joint_index": joint, "rtol": 2e-4, "atol": 2e-4,
               "rebuilt_history_max_abs_error": float(feedback_delta.max())}
    if report:
        report.write_text(json.dumps(dict(summary, fingerprints=hashes,
            actor_sha256=hashlib.sha256(actor.read_bytes()).hexdigest(),
            per_frame_max_abs_error=delta.max(axis=1).tolist(),
            rebuilt_history_per_frame_max_abs_error=feedback_delta.max(axis=1).tolist()), indent=2)+"\n")
    print(json.dumps(summary))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package", type=Path)
    parser.add_argument("actor", type=Path)
    parser.add_argument("--motion", choices=MOTIONS, default="standing_groove")
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    check(args.package, args.actor, args.report, args.motion)
