# MacMimic OpenSprite runtime

The OpenSprite runtime runs the 50 Hz walking and dance policies on the SpacemiT K3 COM260 and the Jetson Orin Nano. This directory contains the native policy runner, motor and IMU interfaces, replay tools and tests. The trained models and their contracts are in [policies](../policies/).

## SpacemiT K3 COM260

On Bianbu RISC-V, the K3 uses native CAN FD ports `can0` through `can3` for the 31 motor drives. Its only supported IMU is OpenIMU, connected directly to `can4`. OpenIMU streams at 800 Hz. The estimator integrates each accepted sample using its sensor timestamp, and the policy reads the latest attitude every 20 ms. A paired Bluetooth Xbox controller supplies walking commands and the operator stop for all three modes.

| Launcher mode | K3 replay | K3 powered trial |
| --- | --- | --- |
| `xbox` | 803 frames compared with the Jetson Orin Nano reference | Walked under Xbox control. The operator ended the run with LB + RB. All 31 drives confirmed disable. |
| `disco-point` | 1,640 frames checked with recorded and rebuilt histories | Completed the 32.8-second dance and returned to standing. The actor and CAN controller recorded zero deadline misses. All 31 drives confirmed disable. |
| `standing-groove` | 600 frames checked with recorded and rebuilt histories | Pending. |

### Build and run

From the repository root on the K3, build the runtime and replay the policy on recorded inputs. The build runs the native tests and all three replays. To repeat a single replay, use the mode name from the table.

```bash
bash sim2real/build-k3.sh
bash scripts/k3-run.sh disco-point --replay
```

For a hardware trial, connect the Xbox controller, support the stationary robot on the sling, and start with the drives disabled. Run `bash scripts/k3-run.sh disco-point --qualify` to collect that mode's full-length disabled run and deadline-fault test. Once both pass, run `bash scripts/k3-run.sh disco-point --powered` at the operator terminal with the cutoff within reach. The launcher requests confirmation before enabling. Hold **LB + RB for three seconds** to request disable and wait for individual confirmation from all 31 drives. See the [K3 setup, mode confirmations and trial records](../sim2real/K3.md).

## Jetson Orin Nano

The Jetson Orin Nano defaults to OpenIMU through a USB-to-CAN FD adapter. Its launcher also supports the original ICM-45686 board with `--imu-backend spi`. For the Jetson build, launchers, sensor measurements and powered trials, see the [Jetson Orin Nano deployment guide](../sim2real/README.md).

## Upstream history

The runtime started from the `codex/supermimic-v5` snapshot of `BeijingDynamics/open_sprite_runtime` at commit `5f8225ce6258cb38db174ee18c55162fa34d96a6`. The upstream project documents the original [CPU replay and closed-loop simulation workflow](https://github.com/TonyInvent/OpenSprite-SuperMimic/blob/fe4e74f96117debbd66e5511af256418e1edcd23/docs/RUNTIME.md).
