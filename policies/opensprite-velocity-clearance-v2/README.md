# OpenSprite v5 Xbox toe clearance V2

**Simulation candidate.** V2 preserved the reduction in scraping and touchdown loads seen with V1. It recovered more often than V1 from identical disturbed states. The original 100k actor still had fewer falls in the strongest end-to-end push test. [V1 with nonlinear parallel ankles](../opensprite-velocity-clearance-v1/README.md#jetson-orin-nano) remains the Jetson default. The launcher and its allowlist have not been updated for V2.

[Watch the 46-second MuJoCo video](OpenSprite-V2.mp4) · [Full repository at the V2 prerelease](https://github.com/TonyInvent/MacMimic/tree/opensprite-velocity-clearance-v2)

The video shows the 34-second scripted Xbox sequence at normal speed, toe clearance at quarter speed and a separate 200 N leftward push at half speed. The push clip runs V2 from reset with seed 201. The controlled comparison below starts all three branches from the same V1 state.

## How the policy changes

The [exporter](../../tools/export_opensprite_clearance.py) keeps the original learned weights, PD profile, 993 observations and 31 raw actions. Feed the final raw actions back into history at 50 Hz. The correction and balance gate run entirely inside [policy.onnx](policy.onnx) with no additional inputs, Python callbacks or external state.

V2 uses the same swing estimate and limits as [V1](../opensprite-velocity-clearance-v1/README.md). Both knee and ankle corrections are multiplied by one balance factor after applying ankle headroom. Two smoothstep curves estimate the disturbance level in each observation frame.

| Input magnitude | Begin fading | Zero correction |
|---|---:|---:|
| Roll and pitch angular velocity combined | 1.20 rad/s | 1.70 rad/s |
| Horizontal components of projected gravity combined | 0.15 | 0.21 |

The gate uses the larger response across these signals and a weighted maximum across ten history frames. A full disturbance suppresses correction immediately when observed and for the next 80 ms. Its influence then fades out by 200 ms if no new disturbance occurs. The controller cannot anticipate a push. A zero gate applies the 100k action for the current observation, which still contains the robot's recent corrected actions.

## Toe clearance and landing force

All 52 matched flat-ground trials per actor stayed upright. The 34 s Xbox sequence includes acceleration to 0.70 m/s, turns in both directions, braking and a stop. Four starting states per command were measured at 500 Hz after 3 s of warmup.

| Measurement | 100k | V1 | V2 |
|---|---:|---:|---:|
| Xbox ramp scuff, mm/m | 98.75 | 10.60 | **10.44** |
| Xbox ramp touchdown force p90, N | 250.6 | 207.2 | **206.2** |
| Xbox ramp downward approach speed p90, m/s | 0.366 | 0.317 | 0.319 |
| Moving toe clearance at 0.40 m/s, mm | 0.35 | 7.92 | 7.94 |
| Scuff at 0.40 m/s, mm/m | 111.40 | 1.10 | 1.26 |
| Scuff across 12 steady commands, mm/m | 96.46 | 10.18 | 10.18 |
| Touchdown force p90 across 12 steady commands, N | 248.5 | 199.6 | 200.5 |

Scuff is integrated front-edge travel above 0.25 m/s with more than 1 N on the front 10% of the sole, divided by total planar distance. Clearance is the median of four trial medians for the lower moving toe corner. Touchdown force is the 90th percentile of peak normal force in the 100 ms after crossing 20 N following at least 60 ms unloaded. These are mechanical proxies. Real floor contact and sound were not measured. Right turns and right diagonals still show appreciable scuff at 36.18 and 34.85 mm/m respectively.

[100k measurements](../opensprite-velocity-clearance-v1/evaluation/baseline.json) · [V1 measurements](../opensprite-velocity-clearance-v1/evaluation/candidate.json) · [V2 measurements](evaluation/candidate.json)

## Push recovery from identical states

All three branches used V1 until push onset, matching the original recovery experiment. The runner checked identical MuJoCo integration state, observation history and previous action before continuing with each actor. The 100k column here means turning off the correction at onset. The simulation provided no push notification to V2.

| Push | Trials | 100k falls | V1 falls | V2 falls |
|---|---:|---:|---:|---:|
| 200 N | 336 | 19 | 26 | 19 |
| 240 N | 336 | 198 | 210 | 191 |
| Total | 672 | 217 | 236 | **210** |

V2 survived 33 cases in which V1 fell. V1 survived 7 in which V2 fell. Compared with turning off the correction, V2 uniquely survived 15 cases and uniquely fell in 8. The largest directional change was for leftward pushes, with 67 falls on V1 and 53 on V2 out of 168.

At 0.70 m/s, a 200 N leftward push at 3.12 s made V1 fall 0.96 s later. V2 stopped applying the ankle correction within 100 ms and stayed upright. Peak V2 tilt was 27.2°. The shaded interval shows the push. Each ankle correction compares the final actor output with the original network evaluated on that branch's own observation.

![Pelvis tilt and left ankle correction following the push](evaluation/recovery_201.png)

[Per-tick trace](evaluation/recovery_201.csv)

## End-to-end robustness

In these trials each actor ran from reset. The same disturbance time can catch different gait phases. Each push applied force in one of four horizontal directions relative to the pelvis heading at onset for 120 ms, followed by 3 s of observation. Here the 100k column means running the original actor from the start.

| Condition | Trials | 100k falls | V1 falls | V2 falls |
|---|---:|---:|---:|---:|
| 13 conditions, seven steady commands | 728 | 0 | 0 | 0 |
| 34 s Xbox ramps | 40 | 0 | 0 | 0 |
| 20, 40, 60, 80, 120 or 160 N | 1,344 | 0 | 0 | 0 |
| 200 N | 224 | 17 | 21 | 15 |
| 240 N | 224 | 97 | 132 | 120 |
| 120 N plus combined stress | 224 | 0 | 0 | 0 |
| 160 N plus combined stress | 224 | 9 | 12 | 7 |

Together with the 672 identical-state trials, this repeats all 3,680 scenarios. V2 ran every scenario. For the first 3,008 cases the comparison reuses the prior 100k and V1 measurements after verifying scenario parameters, model hashes and simulator versions. Repeating both reference actors in the recovery experiment reproduced all 672 original rows exactly. The steady-command median planar velocity error over the last second was 0.0233, 0.0281 and 0.0282 m/s for 100k, V1 and V2 respectively.

The steady conditions include nominal simulation, sliding friction of 0.35/0.55/1.2, training sensor noise and twice that noise, PD gains at 85% or 115%, actuator target delay of 6/10/14/20 ms, and combined stress. Combined stress uses friction 0.55, training noise, 90% gains and 10 ms target delay. The 40 ramps use nominal, 0.35 friction, double noise, 20 ms delay and combined stress. A fall is recorded for root height below 0.25 m or upright cosine below 0.3. Nonfinite simulation state and simulator resets also count as failures.

### Independent checks after selecting the gate

Four gate designs were screened using subsets of the original scenarios. The following 1,120 end-to-end push tests used new seeds and a different set of push times. All three actors ran in this check.

| Push | Trials | 100k falls | V1 falls | V2 falls |
|---|---:|---:|---:|---:|
| 120 or 160 N | 560 | 0 | 0 | 0 |
| 200 N | 280 | 21 | 16 | 11 |
| 240 N | 280 | 124 | 163 | 151 |

The 240 N gap to 100k persisted. Identical-state recovery and the gait before disturbance both matter. The experiments share command and seed groups, so these counts cannot estimate field failure rates or a safe physical force threshold.

Eight [additional Xbox ramps per actor](evaluation/noisy_ramp.json) used the same training-range measurement noise across actors. All completed. Scuff rose from 12.65 mm/m with V1 to 13.99 with V2, compared with 102.60 for 100k. Landing force p90 was 227.0 N with V1 and 227.3 N with V2, compared with 261.3 N for 100k.

The [broader command grid](evaluation/paper_steps.json) recorded zero falls in 2,688 V2 trials and 5.61% median relative tracking error. [Upstream observation replay](evaluation/upstream_history_replay.json) matched the local history implementation over 1,850 simulated frames with maximum absolute action difference below 0.000002. CPU timing here is from the Mac. No Jetson or powered qualification was performed.

[Robustness summary](evaluation/robustness.json) · [4,800 matched trial records, gzip JSONL](evaluation/trials.jsonl.gz) · [Test runner](../../tools/opensprite_validation/robustness.py)

## Reproduce locally

Use the repository's OpenSprite environment with the pinned ONNX dependencies and upstream assets. The default export stays at V1. Use a new output directory. The robustness and noisy ramp scripts use the actor files under policies.

```sh
out=logs/recheck-clearance-v2
p=policies/opensprite-velocity-clearance-v2
.venv/bin/python tools/export_opensprite_clearance.py "$out/actor" --version 2
cmp "$p/policy.onnx" "$out/actor/policy.onnx"
.venv/bin/python -m pytest -q tests/test_clearance_gate.py
.venv/bin/python tools/opensprite_validation/toe_clearance.py "$p" --out "$out/feet.json"
.venv/bin/python tools/opensprite_validation/noisy_ramp.py --out "$out/noisy.json"
.venv/bin/python tools/opensprite_validation/upstream_history.py "$out/actor"
.venv/bin/python tools/opensprite_validation/paper_steps.py "$p" --out "$out/grid.json"
for suite in stress ramp push strong mixed; do
  .venv/bin/python tools/opensprite_validation/robustness.py "$suite" --versions base v1 v2 --out "$out/$suite.jsonl"
done
.venv/bin/python tools/opensprite_validation/robustness.py recovery --start 200 --seeds 12 --versions base v1 v2 --out "$out/recovery.jsonl"
.venv/bin/python tools/opensprite_validation/robustness.py strong --start 300 --seeds 10 --versions base v1 v2 --out "$out/holdout.jsonl"
```
