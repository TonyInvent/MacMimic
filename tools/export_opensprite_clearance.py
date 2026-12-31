"""Build a forward-walking Xbox candidate with a bounded swing correction in the ONNX graph."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np
import onnx
from onnx import helper, numpy_helper

BASE = Path(__file__).resolve().parents[1] / "policies/opensprite-velocity-100k"
BASE_SHA = "2ab5220171e9119028194ce6f0e0700beecfa87deb1af0d8b882340a3ae2de34"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def add_clearance(model, contract, *, version=1):
    graph = model.graph
    clip = graph.node.pop()
    if clip.op_type != "Clip" or list(clip.output) != ["actions"]:
        raise ValueError("Expected the 100k actor's output clip")
    clip.output[0] = "base_actions"
    graph.node.append(clip)

    def op(kind, *args, **attrs):
        name = f"lift_{len(graph.node)}_{kind}"
        inputs = []
        for arg in args:
            if isinstance(arg, str):
                inputs.append(arg)
            else:
                key = f"lift_const_{len(graph.initializer)}"
                array = arg if isinstance(arg, np.ndarray) else np.asarray(arg, np.float32)
                graph.initializer.append(numpy_helper.from_array(array, key))
                inputs.append(key)
        graph.node.append(helper.make_node(kind, inputs, [name], **attrs))
        return name

    def gather(source, indices):
        return op("Gather", source, np.asarray(indices, np.int64), axis=1)

    def smooth(value, start, width):
        t = op("Clip", op("Div", op("Sub", value, start), width), 0., 1.)
        return op("Mul", op("Mul", t, t), op("Sub", 3., op("Mul", 2., t)))

    vx, vy, yaw = [gather("obs", [i]) for i in (990, 991, 992)]
    forward = op("Mul", smooth(vx, .10, .10), op("Sub", 1., smooth(vx, .70, .25)))
    lateral = op("Sub", 1., smooth(op("Abs", vy), .20, .20))
    turning = op("Sub", 1., smooth(op("Abs", yaw), .50, .40))
    enabled = op("Mul", forward, op("Mul", lateral, turning))

    def pair(joint):
        return [contract["joint_names"].index(f"{side}_{joint}_joint") for side in ("left", "right")]

    def flexion(joint, frames_ago=0):
        indices = pair(joint)
        relative = gather("obs", [(9 - frames_ago) * 31 + i for i in indices])
        absolute = op("Add", relative, [contract["default_joint_pos"][i] for i in indices])
        return op("Mul", absolute, [1., -1.])

    # Hip and knee pitch have mirrored axes. Delay the knee signal as speed
    # increases to keep the toe up as the knee starts extending. In turns and
    # diagonal steps, hold the lift a little longer using the preceding frame.
    pace = smooth(vx, .22, .16)
    knee = flexion("knee")
    curve = op("Max", smooth(op("Abs", vy), 0., .2), smooth(op("Abs", yaw), 0., .5))
    delayed = flexion("knee", 2)
    delayed = op("Add", delayed, op("Mul", curve, op("Sub", flexion("knee", 3), delayed)))
    lagged = op("Add", knee, op("Mul", pace, op("Sub", delayed, knee)))
    fast = op("Mul", .6, smooth(vx, .38, .16))
    hip_weight = op("Sub", .5, op("Mul", .15, fast))
    phase = op("Add", lagged, op("Mul", hip_weight, flexion("hip_pitch")))
    threshold = op("Sub", .40, op("Mul", .02, fast))
    width = op("Add", .27, op("Mul", .06, fast))
    lift = op("Mul", enabled, smooth(phase, threshold, width))
    knee_gain = op("Sub", op("Mul", .48, pace), .16)
    knee_change = op("Mul", op("Mul", lift, knee_gain), [1., -1.])
    # At 0.25 rad/action, cap added dorsiflexion at 0.34 rad and the
    # corrected target at 0.40 rad, preserving larger base commands.
    ankles = pair("ankle_pitch")
    headroom = op("Relu", op("Sub", 1., gather("base_actions", ankles)))
    ankle_gain = op("Sub", 1.36, op("Mul", .16, pace))
    ankle_change = op("Min", op("Mul", lift, ankle_gain), headroom)
    changes = op("Concat", knee_change, ankle_change, axis=1)
    if version == 2:
        # Term-major observation history, oldest first. Ignore yaw rate during turns.
        def horizontal_norm(offset):
            x, y = (gather("obs", list(range(i, i + 30, 3))) for i in (offset, offset + 1))
            return op("Sqrt", op("Add", op("Mul", x, x), op("Mul", y, y)))

        rate = smooth(horizontal_norm(930), 1.2, .5)
        tilt = smooth(horizontal_norm(960), .15, .06)
        # Fast suppression, then hold for 80 ms and fade back by 200 ms.
        memory = [.074, .259, .5, .741, .926, 1., 1., 1., 1., 1.]
        risk = op("Mul", op("Max", rate, tilt), memory)
        gate = op("Sub", 1., op("ReduceMax", risk, axes=[1], keepdims=1))
        # Gate after the ankle cap so partial suppression also scales capped targets.
        changes = op("Mul", changes, gate)
    mapping = np.eye(31, dtype=np.float32)[pair("knee") + ankles]
    corrected = op("Add", "base_actions", op("MatMul", changes, mapping))
    graph.node.append(helper.make_node("Clip", [corrected, "lower", "upper"], ["actions"]))
    onnx.checker.check_model(model)


def export(destination, *, version=1):
    if version not in (1, 2):
        raise ValueError("Unsupported clearance version")
    contract = json.loads((BASE / "contract.json").read_text())
    bundle = json.loads((BASE / "bundle.json").read_text())
    if contract["policy_onnx_sha256"] != BASE_SHA or digest(BASE / "policy.onnx") != BASE_SHA:
        raise ValueError("Unexpected base actor")
    for name, sha in bundle["files_sha256"].items():
        if digest(BASE / name) != sha:
            raise ValueError(f"Base package checksum mismatch for {name}")
    model = onnx.load(BASE / "policy.onnx")
    add_clearance(model, contract, version=version)
    destination.mkdir(parents=True, exist_ok=False)
    onnx.save(model, destination / "policy.onnx")
    shutil.copyfile(BASE / "training_control_profile.json", destination / "training_control_profile.json")
    contract.pop("parity_max_abs_error")
    contract.update(base_policy_sha256=BASE_SHA, policy_variant=f"forward_toe_clearance_v{version}",
                    policy_onnx_sha256=digest(destination / "policy.onnx"), hardware_qualified=False)
    (destination / "contract.json").write_text(json.dumps(contract, indent=2) + "\n")
    bundle["files_sha256"] = {name: digest(destination / name) for name in bundle["files_sha256"]}
    (destination / "bundle.json").write_text(json.dumps(bundle, indent=2) + "\n")
    files = [*bundle["files_sha256"], "bundle.json"]
    (destination / "SHA256SUMS").write_text("".join(f"{digest(destination / name)}  {name}\n" for name in files))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--version", type=int, choices=(1, 2), default=1)
    args = parser.parse_args()
    export(args.destination, version=args.version)
