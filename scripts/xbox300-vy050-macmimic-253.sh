#!/bin/bash
# Default to file-only replay. Powered runs require a matching profile and IMU.
set -euo pipefail
repo=$(cd "$(dirname "$0")/.." && pwd)
runtime="$repo/runtime"
hardware="$repo/sim2real/hardware"
cd "$repo/sim2real/build/jetson253"
profile=
operation=
imu_backend=canfd
imu_options=()
while (($#)); do
  case "$1" in
    --clearance-v1|--baseline-100k)
      [[ -z $profile ]] || { echo "Choose one Xbox profile." >&2; exit 2; }
      profile=$1 ;;
    --replay|--powered|--qualify|--check-cache) [[ -z $operation ]] || exit 2; operation=$1 ;;
    --imu-backend) [[ ${2:-} == canfd || ${2:-} == spi ]] || exit 2; imu_backend=$2; shift ;;
    --imu-can-interface) [[ -n ${2:-} ]] || exit 2; imu_options+=(--imu-can-interface "$2"); shift ;;
    *) echo "Usage: $0 [--clearance-v1|--baseline-100k] [--replay|--qualify|--check-cache|--powered] [--imu-backend canfd|spi] [--imu-can-interface IFACE]" >&2; exit 2 ;;
  esac
  shift
done
if [[ -z $profile ]]; then profile=--clearance-v1; fi
if [[ -z $operation ]]; then operation=--replay; fi
[[ $(hostname -s) == tony-jetson && $(id -un) == tony  ]]
python=${SPRITE_PYTHON:-/home/tony/open_sprite_runtime/.venv/bin/python}
export LD_LIBRARY_PATH="$PWD/build" PYTHONPATH="$runtime/src"
sha256sum --check trial.sha256
if [[ $profile == --clearance-v1 ]]; then
  bundle="$repo/policies/opensprite-velocity-clearance-v1"
  variant=(--clearance-v1)
  confirmation=CLEARANCE1
  cache="$PWD/qualification/clearance-v1-geometry-$imu_backend"
  echo "Xbox toe-clearance V1 / nonlinear CAD ankle linkage"
  (cd "$bundle" && sha256sum --check SHA256SUMS)
  "$python" "$runtime/tools/verify_xbox_clearance.py" "$bundle" \
    --binary "$PWD/build/sprite_supermimic_replay" --ankle-binary "$PWD/build/test_ankle_linkage" \
    --report "$PWD/clearance-v1-replay.json"
else
  bundle="$repo/policies/opensprite-velocity-100k"
  variant=()
  confirmation=XBOX300
  cache="$PWD/qualification/$imu_backend"
  echo "Xbox baseline 100k / linear ankle calibration"
  if [[ $operation == --replay ]]; then
    "$python" -m open_sprite_runtime.supermimic_run002 verify --bundle "$bundle"
    replay=$(mktemp -d "$PWD/baseline-XXXXXX")
    trap 'rm -f "$replay/output.bin" "$replay/output.bin.timing.csv" "$replay/output.bin.timing.json"; rmdir "$replay"' EXIT
    build/sprite_supermimic_replay "$bundle/policy.onnx" "$repo/sim2real/evidence/xbox803-input.bin" \
      "$replay/output.bin" --threads 2 --warmup 100 --macmimic-100k
    cmp "$replay/output.bin" replay.bin
    echo "PASS: 803 baseline frames, no hardware IO"
  fi
fi
if [[ $operation == --replay ]]; then exit 0; fi
if [[ $operation == --powered && ( ! -t 0 || ! -t 1 ) ]]; then
  echo "Start the powered trial at the operator terminal." >&2
  exit 2
fi
if [[ $operation != --check-cache && ! -r /dev/input/js0 ]]; then
  echo "Connect the Xbox controller before starting." >&2
  exit 2
fi
[[ $(cat /sys/module/kcan/srcversion) == 404E8D65A6EFF60079EAEC1 ]] || { echo "KCAN echo-order driver required." >&2; exit 1; }
export SPRITE_INFERENCE_THREADS=2 SPRITE_NO_ORT_SPINNING=1
unset SPRITE_INFERENCE_DIAGNOSTICS
# Give only this launcher and its descendants a temporary RT priority limit.
# CAN selects FIFO 50 on CPU 2. Only the two compute threads select RR 1.
if [[ $(ulimit -r) != 50 ]]; then sudo prlimit --pid "$$" --rtprio=50:50; fi
build/sprite_can_shadow --check-commissioning-scheduler 2
mkdir -p "$cache"
exec 9>qualification/operator.lock
flock -n 9 || { echo "Another Xbox 300 session is active." >&2; exit 1; }
output=$PWD
new_output() {
  if [[ $output == "$PWD" ]]; then
    output=$(mktemp -d "$PWD/trial-XXXXXX")
    echo "Evidence: $output"
  fi
}
run_phase() {
  local phase=$1
  shift
  "$python" -u "$runtime"/tools/run_supermimic_commissioning.py \
    --runtime-root "$runtime" --bundle "$bundle" "${variant[@]}" \
    --hardware "$hardware/hardware.json" \
    --joint-limits "$hardware/joint-limits.json" \
    --build "$PWD/build" --icm "$PWD/icm/sprite_icm45686" \
    --imu-backend "$imu_backend" "${imu_options[@]}" \
    --lock "/home/tony/supermimic-run002-20261106/commissioning.lock" --output "$output/$phase" \
    --tracked-startup "$hardware/reviewed-profile" \
    --training-full-body --direct-policy-start --coherent-action-send --sling-window \
    --operator-status "$output/$phase-operator.log" --gamepad-control-device /dev/input/js0 \
    --cpu-frequency-socket /run/open-sprite-cpu-frequency/lease.sock "$@"
}
ensure_phase() {
  local phase=$1 evidence_flag=$2
  shift 2
  local cached="$cache/$phase" candidate
  # The powered process verifies both reports together before opening devices.
  if [[ $operation == --powered && -f $cached/commissioning.json ]]; then
    return 0
  fi
  # Older launches kept a single cache for both IMUs. Recover matching trials.
  for candidate in "$cached" "$PWD/qualification/$phase" "$PWD"/trial-*/"$phase"; do
    [[ -f $candidate/commissioning.json ]] || continue
    if run_phase check --check-saved-evidence "$evidence_flag" "$candidate"; then
      ln -sfnT "$(readlink -f "$candidate")" "$cached"
      return 0
    fi
  done
  if [[ $operation != --qualify ]]; then
    echo "Missing matching $imu_backend $phase evidence. Run --qualify for this IMU." >&2
    return 1
  fi
  new_output
  echo "Running $phase once for this build. Keep the robot supported and stationary."
  run_phase "$phase" "$@"
  ln -sfnT "$output/$phase" "$cached"
}
ensure_phase disabled --passed-disabled
ensure_phase fault --passed-deadline-fault --deadline-fault
if [[ $operation != --powered ]]; then exit 0; fi
echo "Command limits: forward +0.70, reverse -0.50, lateral +/-0.50 m/s; yaw +/-0.70 rad/s. Full-speed forward braking takes up to 4 seconds."
echo "Full-gain standing for 20 seconds after IMU calibration, then a 300-second Xbox input window."
echo "Keep fall protection, clear the travel area, and keep the motor power cutoff within reach."
echo "After XBOX_WINDOW_OPEN, center sticks, release LT, then hold LT to move. Releasing LT brakes."
echo "Release LB and RB once, then hold both continuously for 3 seconds to end the run and disable all 31 drives."
read -r -p "With the robot supported, stationary and drives disabled, type $confirmation to start: " ready
[[ $ready == "$confirmation" ]] || exit 2
new_output
run_phase powered --enable-suspended --passed-disabled "$cache/disabled" --passed-deadline-fault "$cache/fault"
