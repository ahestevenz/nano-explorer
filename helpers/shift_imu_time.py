#!/usr/bin/env python3
"""
Apply Kalibr's camera-IMU time offset to `nano-explorer map record` datasets,
so ORB-SLAM3 (which doesn't estimate the offset) sees both streams on one clock.

    python3 helpers/shift_imu_time.py ~/recordings/seq*

Kalibr reports the offset as t_imu = t_cam + shift (calib01: shift = -18.4 ms,
frames are stamped 18.4 ms after the IMU sees the same motion). The frame
stamps can't move: ORB-SLAM3's EuRoC loader finds each image by its timestamp
(cam0/data/<t>.png). So the IMU stamps move instead, by -shift (+18.4 ms),
which lines the streams up the same way.

The original is kept as mav0/imu0/data_unshifted.csv and the shift is noted in
meta.json ("time_shift"). A recording that is already shifted, or has no
camera (IMU-only), is skipped. Only the timestamp column changes. Needs only
the standard library.
"""

import argparse
import json
import shutil
import sys
from pathlib import Path
from typing import List, Optional

# Kalibr calib01 (2026-12-02, measured tagSize): t_imu = t_cam + shift.
KALIBR_SHIFT_MS = -18.4


def shift_recording(root: Path, shift_ms: float) -> str:
    """Move root's IMU timestamps by -shift_ms; returns what was done (or why not)."""
    imu = root / "mav0/imu0/data.csv"
    orig = root / "mav0/imu0/data_unshifted.csv"
    meta_path = root / "meta.json"
    if not imu.exists():
        return f"skipped: {imu} not found"
    if not (root / "mav0/cam0").is_dir():
        return "skipped: no camera (IMU-only recording)"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    if orig.exists() or "time_shift" in meta:
        return "skipped: already shifted"

    offset_ns = int(round(-shift_ms * 1e6))
    shutil.copy2(str(imu), str(orig))
    out = []
    for line in orig.read_text().splitlines():
        if not line.strip() or line.startswith("#"):
            out.append(line)
            continue
        cols = line.split(",")
        out.append(",".join([str(int(cols[0]) + offset_ns)] + cols[1:]))
    imu.write_text("\n".join(out) + "\n")

    meta["time_shift"] = {
        "kalibr_shift_ms": shift_ms,
        "imu_offset_ns": offset_ns,
        "original": "mav0/imu0/data_unshifted.csv",
    }
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")
    return f"IMU stamps {offset_ns / 1e6:+.1f} ms; original kept as data_unshifted.csv"


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n", maxsplit=1)[0])
    parser.add_argument("dirs", nargs="+", type=Path, metavar="DIR", help="Recording directories")
    parser.add_argument(
        "--shift-ms",
        type=float,
        default=KALIBR_SHIFT_MS,
        help="Kalibr's timeshift cam0 to imu0 in ms, t_imu = t_cam + shift "
        f"(default: {KALIBR_SHIFT_MS})",
    )
    args = parser.parse_args(argv)

    for root in args.dirs:
        print(f"{root}: {shift_recording(root, args.shift_ms)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
