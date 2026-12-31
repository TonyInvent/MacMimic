# Xbox Toe Clearance V1 on Jetson Orin Nano

The operator reported normal walking and no visible sliding of the front edge of the foot during this trial. Sole contact and scuff distance were not instrumented. The trial used the V1 policy and nonlinear ankle geometry together.

The first disabled attempt (`trial-t9Hdvb`) stopped at the startup pose limit before any target or drive enable. Both disabled qualification and the deliberate deadline fault check subsequently passed in `trial-VzygBf` with fingerprints matching the powered run.

The [offline replay](xbox-clearance-v1-replay.json) compared 1,700 frames. The native and Python raw actions matched exactly. Maximum absolute raw action error against the simulation recording was 5.48 × 10⁻⁶.

## Powered run in `trial-enPcwp/powered`

- OpenIMU on CAN FD, full training gains, Xbox control, `opensprite-cad-geometry-v1`.
- Policy SHA-256 `6ac73696520499aaaa27c309086c6bf57f687e32a0adf3527e0fdcbc033dcec4`.
- The 11,427 recorded policy inputs covered commanded forward speeds from −0.158 to +0.618 m/s and yaw rates from −0.700 to +0.700 rad/s. The lateral command remained zero.
- Zero deadline misses. Maximum time from oldest feedback to target acceptance was 10.282282 ms. The TX audit passed for 11,426 groups and 354,206 motor dispatches.
- The four ankle motors recorded zero torque saturations and zero feedback torque excursions. Peak commanded torque was 5.751 N·m and peak measured torque was 5.341 N·m.
- The operator held LB+RB about 209 seconds after the standing check. All 31 drives confirmed disable. The scheduled 300-second window ended early, so the commissioning report retained `passed: false`, `hardware_qualified: false` and `powered_walking_ready: false`.

The [recorded counters and fingerprints](xbox-clearance-v1-powered.json) come from the qualification, commissioning, CAN and TX audit reports. The recorded `duration_s` is the scheduled duration including standing and braking. Command ranges come from `native.bin.inputs` and the stop time comes from the operator event log.
