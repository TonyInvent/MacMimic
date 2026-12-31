"""Replay fixed V1 feedback and compare the actor with the recorded Mac simulation."""

import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import onnxruntime as ort

from open_sprite_runtime.contracts import PolicyContract
from open_sprite_runtime.policy_shadow import PolicyObservationHistory
from open_sprite_runtime.supermimic_replay import NATIVE_RECORD, file_sha256, verify_case
from open_sprite_runtime.supermimic_run002 import CLEARANCE_V1_CONTRACT_SHA, verify_bundle

FIXTURE_SHA = "9f86ba73411bf1ca84b1a27be2651467d3f136f370da93aaaea620630faa417e"


def python_replay(contract, inputs):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    session = ort.InferenceSession(str(contract.path.parent / "policy.onnx"), options,
                                   providers=["CPUExecutionProvider"])
    history = PolicyObservationHistory(contract)
    previous = np.zeros(31, np.float32)
    actions = []
    for row in inputs:
        history.append(row[:31], row[31:62], previous, row[62:65], row[65:68])
        obs = history.observation(row[68:71])
        previous = session.run(["actions"], {"obs": obs[None]})[0][0]
        actions.append(previous)
    return np.asarray(actions)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package", type=Path)
    parser.add_argument("--binary", type=Path, help="Also verify the native replay executable")
    parser.add_argument("--ankle-binary", type=Path, help="Check geometry feedback and protected ankle payloads")
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    if args.ankle_binary and not args.binary:
        parser.error("--ankle-binary requires --binary")
    binding = verify_bundle(args.package)
    contract = PolicyContract.load(args.package / "contract.json")
    fixture = args.package / "clearance_replay.npz"
    if file_sha256(contract.path) != CLEARANCE_V1_CONTRACT_SHA or file_sha256(fixture) != FIXTURE_SHA:
        raise ValueError("Expected the released Xbox clearance V1 contract and fixture")
    with np.load(fixture, allow_pickle=False) as data:
        inputs, reference = data["inputs"], data["raw_actions"]
    if inputs.shape != (1700, 71) or reference.shape != (1700, 31):
        raise ValueError("Incomplete V1 replay")
    report = dict(frames=len(inputs), policy_sha256=binding["policy_sha256"], fixture_sha256=FIXTURE_SHA)
    if args.binary:
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "native"
            native = verify_case(contract, inputs, args.binary, folder, handoff=True, threads=2, warmup=100)
            if not native["passed"]:
                raise ValueError(f"Native/Python mismatch: {native['native_vs_python_max_abs_error']}")
            records = np.fromfile(folder / "native.bin", dtype=NATIVE_RECORD)
            actual = records["raw"]
            report["native"] = native
            if args.ankle_binary:
                tools = Path(__file__).resolve().parent
                hardware = tools.parents[1] / "sim2real/hardware"
                kin = Path(tmp) / "kinematics.tsv"
                subprocess.run([sys.executable, tools / "export_native_kinematics_config.py",
                                "--hardware", hardware / "hardware.json", "--contract", contract.path,
                                "--output", kin], check=True)
                gains = [np.broadcast_to(contract.data[name], (len(records), 31))
                         for name in ("stiffness", "damping")]
                rows = np.column_stack((inputs[:, :62], records["target"], *gains)).astype("<f8")
                result = subprocess.run([args.ankle_binary, hardware / "reviewed-profile", kin],
                                        input=rows.tobytes(), stdout=subprocess.PIPE, check=True)
                report["ankles"] = json.loads(result.stdout)
                print("Ankle geometry preview", report["ankles"])
    else:
        actual = python_replay(contract, inputs)
    np.testing.assert_allclose(actual, reference, rtol=2e-4, atol=2e-4, equal_nan=False)
    report.update(passed=True, max_abs_raw_error=float(np.max(np.abs(actual - reference))))
    if args.report:
        args.report.write_text(json.dumps(report, indent=2) + "\n")
    print(f"PASS: {len(inputs)} frames, max raw error {report['max_abs_raw_error']:.8g}, no hardware IO")


if __name__ == "__main__":
    main()
