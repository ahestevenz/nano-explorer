#!/bin/bash
# Run ORB-SLAM3 offline on recordings: monocular, monocular-inertial and
# gyro-aided monocular (entry point of the orbslam3-offline image; see the
# Dockerfile).
#
#   run.sh [SEQ ...]      default: every seq* in /recordings
#
# Mounts: /recordings (datasets, IMU already time-shifted), /config
# (config/models), /results (written: /results/<seq>/<mode>/).
# Environment: MODES (default "mono mono_gyro"; mono_inertial needs an
# orbslam3_mono_inertial.yaml in /config, no longer in the repo), STEP (every Nth frame,
# default 1; 5 is about the robot's live rate), SPEED (1 real time, 0 as fast
# as possible).
set -euo pipefail

VOCABULARY=/pyorbslam/src/ORB_SLAM3/Vocabulary/ORBvoc.txt
RUNNER=/runner/build/orbslam3_offline
MODES=${MODES:-"mono mono_gyro"}
STEP=${STEP:-1}
SPEED=${SPEED:-1}

if [ $# -gt 0 ]; then
    seqs=("$@")
else
    seqs=()
    for d in /recordings/seq*/; do seqs+=("$(basename "$d")"); done
fi

suffix=""
[ "$STEP" != "1" ] && suffix="_step$STEP"

for seq in "${seqs[@]}"; do
    for mode in $MODES; do
        case $mode in
            mono) settings=/config/orbslam3_mono.yaml ;;
            mono_inertial) settings=/config/orbslam3_mono_inertial.yaml ;;
            mono_gyro) settings=/config/orbslam3_mono_gyro.yaml ;;
            *) echo "unknown mode: $mode" >&2; exit 2 ;;
        esac
        out=/results/$seq/$mode$suffix
        # Start clean, so files from an earlier run (summary.txt, kf_map*.txt)
        # can't be mistaken for this run's when it crashes.
        rm -rf "$out"
        mkdir -p "$out"
        echo "=== $seq $mode$suffix -> $out"
        # Run inside $out so anything ORB-SLAM3 writes to the cwd lands there.
        if (cd "$out" && "$RUNNER" "$mode" "$VOCABULARY" "$settings" "/recordings/$seq" "$out" \
                --step "$STEP" --speed "$SPEED" > log.txt 2>&1); then
            grep -E '^(pct_|maps_|imu_|first_ok)' "$out/summary.txt" | sed 's/^/    /'
        else
            echo "    FAILED (exit $?), see $out/log.txt"
            tail -n 5 "$out/log.txt" | sed 's/^/    /'
        fi
    done
done
