"""
Gyro samples for ORB-SLAM3's gyro-aided monocular mode (ADDING_IMU.md, option C).

The pyorbslam fork's gyro aid (settings key GyroAid.Enabled) replaces the
rotation of ORB-SLAM3's constant-velocity motion model with the gyro's yaw
between frames, so a turn starting or stopping doesn't break tracking. It needs,
with every frame, the IMU samples up to that frame's timestamp, on the same
clock: this module collects them from ImuReader and hands them over in the
layout the binding's process_image_imu_mono() takes.

    feed = GyroFeed(ImuReader(bus=0), time_shift_ms=-18.4)
    feed.start()
    ...
    frame, t_frame_ns = cam.read_stamped()
    imu = feed.samples_until(t_frame_ns)   # N x 7: acc xyz, gyro xyz, t [s]
    ...
    feed.stop()

Camera and IMU both stamp on CLOCK_MONOTONIC, but the camera's stamp lags the
motion it shows: Kalibr measured t_imu = t_cam + shift (shift -18.4 ms, calib01),
so each IMU stamp is moved by -shift (+18.4 ms) to line up with the frames, as
helpers/shift_imu_time.py does for the recordings.
"""

from typing import Any, List

import cv2
import numpy as np
from loguru import logger

from lib.imu import ImuSample

# Columns of the binding's IMU array (pyorbslam ORBSlamPython.cpp, convertImuFromNDArray).
IMU_COLUMNS = 7


def read_time_shift_ms(settings: Any) -> float:
    """
    Camera-IMU time shift [ms] (Kalibr: t_imu = t_cam + shift) from the
    "GyroAid.TimeShiftMs" key of an ORB-SLAM3 settings file.

    Raises:
        ValueError: if the key is missing or not a number.
    """
    fs = cv2.FileStorage(str(settings), cv2.FILE_STORAGE_READ)
    try:
        node = fs.getNode("GyroAid.TimeShiftMs")
        if node.empty() or not (node.isReal() or node.isInt()):
            raise ValueError(
                f"GyroAid.TimeShiftMs missing in {settings}: the camera-IMU time shift "
                "from Kalibr (t_imu = t_cam + shift), e.g. -18.4"
            )
        return float(node.real())
    finally:
        fs.release()


class GyroFeed:
    """
    Owns an ImuReader, buffers its samples and returns, per frame, the ones up to
    that frame's timestamp (time shift applied); later ones wait for the next frame.

    If the reader fails (the BNO055 stops answering), the error is logged once
    and every later frame gets no samples: ORB-SLAM3 then falls back to its own
    motion model for those frames instead of SLAM stopping.

    Args:
        reader:         ImuReader, not started yet (anything with start(), drain()
                        -> List[ImuSample], stop() and stats()).
        time_shift_ms:  Kalibr's camera-IMU time shift, t_imu = t_cam + shift.
    """

    def __init__(self, reader: Any, time_shift_ms: float):
        self._reader = reader
        self.time_shift_ms = time_shift_ms
        self._offset_ns = int(round(-time_shift_ms * 1e6))
        self._pending: List[ImuSample] = []
        self._failed = False
        self.samples_sent = 0

    def start(self) -> None:
        """Start the IMU reader."""
        self._reader.start()

    def stop(self) -> Any:
        """Stop the IMU reader (safe if it never started); returns its ImuStats."""
        self._reader.stop()
        return self._reader.stats()

    @property
    def failed(self) -> bool:
        """True once the reader has failed; no more samples will come."""
        return self._failed

    def samples_until(self, t_frame_ns: int) -> np.ndarray:
        """
        IMU samples with a (shifted) stamp at or before t_frame_ns, oldest first,
        as an N x 7 float64 array: acc x, y, z [m/s²], gyro x, y, z [rad/s],
        t [s]. N may be 0.
        """
        if not self._failed:
            try:
                self._pending.extend(self._reader.drain())
            except RuntimeError as e:
                self._failed = True
                logger.error(
                    f"IMU stopped ({e}); continuing without the gyro aid (plain monocular "
                    "motion model) for the rest of this run"
                )

        n = 0
        while n < len(self._pending) and self._pending[n].t_ns + self._offset_ns <= t_frame_ns:
            n += 1
        ready, self._pending = self._pending[:n], self._pending[n:]
        self.samples_sent += n

        out = np.empty((n, IMU_COLUMNS), dtype=np.float64)
        for i, s in enumerate(ready):
            out[i, 0:3] = s.acc
            out[i, 3:6] = s.gyro
            out[i, 6] = (s.t_ns + self._offset_ns) * 1e-9
        return out
