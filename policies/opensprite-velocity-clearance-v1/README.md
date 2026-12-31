# OpenSprite v5 Xbox Toe Clearance V1

The default Jetson Xbox profile adds a bounded knee and ankle-pitch correction to the seed 49, update 100,000 velocity ONNX. The 993-input, 31-output interface, previous-action feedback convention and original PD profile apply. Feed the final raw output back into history. The learned weights are frozen. The correction was tuned in closed-loop MuJoCo simulations. The Jetson runtime pairs V1 with nonlinear parallel ankle geometry. In a [powered OpenSprite trial](../../sim2real/evidence/xbox-clearance-v1-powered.md), the operator reported normal walking with no visible front-edge sliding.

## Control behavior

The correction uses mirrored hip and knee pitch to estimate swing for each leg. It blends in delayed knee flexion from 40–60 ms of measured history to maintain toe lift during knee extension. At normal walking speeds it adds up to 0.08 rad of knee flexion. At slow speeds the knee adjustment can reach 0.04 rad toward extension. Added ankle dorsiflexion is bounded by 0.34 rad and the available target headroom up to 0.40 rad. Existing higher base targets pass through. Smooth command gates select forward walking, fading out between 0.70 and 0.95 m/s, at high lateral speed or high yaw rate. The correction is zero for standing, reverse, pure lateral and turn-in-place commands.

## Simulation comparison

Four matched starts per command, flat ground, 500 Hz contact sampling and 50 Hz control. Scuff distance sums front-edge travel on both feet when horizontal edge speed exceeds 0.25 m/s and contact load on the front 10% of the sole length exceeds 1 N. The denominator is the robot's integrated horizontal travel. Clearance uses the lower front corner of each sole box. Impact is the 90th percentile across steps of the peak normal force on one foot in the first 100 ms after crossing 20 N, following at least 60 ms below 20 N. These are mechanical proxies for scraping and landing softness. Acoustic noise and physical foot geometry require hardware measurements.

| Command | Scuff mm/m, base → v1 | Landing peak p90 N, base → v1 |
| --- | ---: | ---: |
| 0.20 m/s | 45.8 → 2.5 | 252 → 175 |
| 0.40 m/s | 111.4 → 1.1 | 223 → 189 |
| 0.70 m/s | 83.4 → 7.0 | 259 → 221 |
| 0.40 m/s, yaw −0.50 rad/s | 119.6 → 36.2 | 218 → 204 |
| 0.40 m/s, lateral −0.20 m/s | 110.2 → 34.8 | 238 → 187 |
| 34 s acceleration, turns and braking | 98.8 → 10.6 | 251 → 207 |

All 52 trials per policy stayed upright. At 0.40 m/s the median of the four moving-edge clearance medians increased from 0.35 to 7.92 mm. At 0.20 m/s the p90 downward approach speed rose slightly from 0.227 to 0.230 m/s. Check very slow steps and rightward maneuvers on the actual floor. The wider 2,688-trial simulation grid recorded zero falls with median command error of 5.61% (base 5.57%). See the [baseline](evaluation/baseline.json), [candidate](evaluation/candidate.json), [grid](evaluation/paper_steps.json) and [observation replay](evaluation/upstream_history_replay.json).

## Reproduce from the repository root

Use the OpenSprite environment and assets described in the [base package](../opensprite-velocity-100k/README.md). The exporter requires a new output directory.

```sh
.venv/bin/python tools/export_opensprite_clearance.py logs/clearance-rebuild
.venv/bin/python tools/opensprite_validation/toe_clearance.py policies/opensprite-velocity-100k --out logs/base-feet.json
.venv/bin/python tools/opensprite_validation/toe_clearance.py logs/clearance-rebuild --out logs/new-feet.json
.venv/bin/python tools/opensprite_validation/upstream_history.py logs/clearance-rebuild
.venv/bin/python tools/opensprite_validation/paper_steps.py logs/clearance-rebuild --out logs/clearance-steps.json
```

## Jetson Orin Nano

Use the [main checkout](https://github.com/TonyInvent/MacMimic/tree/main) for the updated runtime and scripts. The original release tag predates the nonlinear ankle integration. The ZIP contains the model, control profile, contract, reference replay, measurements and [comparison video](clearance_comparison.mp4). Run the commands from the repository root as the usual Jetson operator. Rebuild after updating because the runtime checksums changed.

### Offline replay

```bash
bash sim2real/build-jetson.sh
bash scripts/xbox300-vy050-macmimic-253.sh --replay
```

The build first runs the original 803-frame regression. The second command verifies the V1 package and compares all 1,700 frames of recorded simulation feedback against native and Python inference, including raw-action recurrence and the 100-frame startup handoff. Expect `PASS: 1700 frames` and inspect `sim2real/build/jetson253/clearance-v1-replay.json`. The V1 model SHA-256 starts with `6ac73696520499aa`. The [replay report](../../sim2real/evidence/xbox-clearance-v1-replay.json) also checks the linkage solver with synthetic encoder inputs and motor torque previews. Running without arguments or with only `--clearance-v1` stops after replay.

### Disabled qualification

Use the [Jetson hardware setup](../../sim2real/README.md#commission-on-the-prepared-robot) for KCAN and OpenIMU. With the robot supported, stationary, drives disabled and Xbox connected, run both checks. The V1 cache is separate for each IMU. For the original SPI board, append `--imu-backend spi` to every hardware command.

```bash
bash scripts/xbox300-vy050-macmimic-253.sh --qualify
bash scripts/xbox300-vy050-macmimic-253.sh --check-cache
```

### Operator-confirmed trial

After successful replay and disabled and deadline-fault checks, the onsite operator runs the following at the Jetson terminal with fall protection, a clear travel area and the power cutoff within reach.

```bash
bash scripts/xbox300-vy050-macmimic-253.sh --powered
```

Confirm the V1 banner and type `CLEARANCE1` at the prompt. After calibration and supported standing, wait for `XBOX_WINDOW_OPEN`, center the sticks, release LT and hold LT to move. Start with slow straight steps. Compare toe drag and landing sound against the original on the same surface at matched commands. Pay particular attention to right turns, diagonally right steps and braking. Releasing LT ramps down the command. Release both bumpers once and then hold LB+RB for three seconds to request disable. Check all 31 disable confirmations and the TX audit. Record the trial directory and operator observations.

### Roll back to the original 100k policy

Append `--baseline-100k` to every launcher command above. This selects the original model and linear ankle mapping. Verify the 803-frame replay and use the baseline's own qualification records. The powered confirmation is `XBOX300`.
