"""Check the exported balance gate with the real OpenSprite velocity actors."""

import hashlib
from pathlib import Path

import numpy as np
import pytest

ort = pytest.importorskip("onnxruntime")
pytest.importorskip("onnx")
from tools.export_opensprite_clearance import BASE, export


@pytest.fixture(scope="module")
def actors(tmp_path_factory):
    root = tmp_path_factory.mktemp("clearance")
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    paths = [BASE / "policy.onnx"]
    for v in (1, 2):
        package = root / str(v)
        export(package, version=v)
        path = package / "policy.onnx"
        reference = BASE.parent / f"opensprite-velocity-clearance-v{v}" / "policy.onnx"
        assert hashlib.sha256(path.read_bytes()).digest() == hashlib.sha256(reference.read_bytes()).digest()
        paths.append(path)
    return [ort.InferenceSession(str(p), options, providers=["CPUExecutionProvider"]) for p in paths]


def swing(batch):
    obs = np.zeros((batch, 993), dtype=np.float32)
    obs[:, 3:310:31] = .5
    obs[:, 9:310:31] = -.5
    obs[:, 962:990:3] = -1.
    obs[:, 990] = .4
    return obs


def check_gate(actors, obs, expected):
    base, v1, v2 = [actor.run(["actions"], {"obs": obs})[0] for actor in actors]
    assert np.all(np.max(np.abs(v1 - base), axis=1) > .1)
    np.testing.assert_allclose(v2, base + np.asarray(expected)[:, None] * (v1 - base), atol=2e-6)


def test_balance_gate_scale_and_axes(actors):
    obs = swing(7)
    obs[1, 957:959] = [.87, 1.16]  # Roll/pitch rate norm of 1.45 rad/s
    obs[2, 958] = -2.
    obs[3, 987] = .18
    obs[4, 988] = -.22
    obs[5, 959] = 3.  # Yaw alone should not turn off clearance.
    obs[6, 987:989] = [.13, -.18]
    check_gate(actors, obs, [1, .5, 0, .5, 0, 1, 0])


def test_balance_gate_release(actors):
    obs = swing(11)
    for age in range(10):
        obs[age, 957 - 3 * age] = -2.
    check_gate(actors, obs, [0, 0, 0, 0, 0, .074, .259, .5, .741, .926, 1])


def test_no_residual_outside_forward_walking(actors):
    obs = swing(5)
    obs[:, -3:] = [[0, 0, 0], [-.4, 0, 0], [0, .2, 0], [0, 0, .5], [.4, 0, 1.]]
    base, v1, v2 = [actor.run(["actions"], {"obs": obs})[0] for actor in actors]
    np.testing.assert_array_equal(base, v1)
    np.testing.assert_array_equal(base, v2)
