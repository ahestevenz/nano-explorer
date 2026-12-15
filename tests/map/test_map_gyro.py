"""
Tests for `map slam --gyro-aid` (ADDING_IMU.md, option C): the CLI flag,
lib/map/gyro_feed.py, and the gyro-aid paths in lib/map/slam.py. Kept apart from
test_map.py, which is at the module-length limit.

Run with:
    pytest tests/map/ -v
"""

import argparse
import os
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

os.environ.setdefault("OPENBLAS_CORETYPE", "ARMV8")

from lib.settings import PROJECT_ROOT_PATH, NanoSettings


def _parse(args: list) -> argparse.Namespace:
    from commands.mapping import register

    parser = argparse.ArgumentParser(prog="nano-explorer")
    sub = parser.add_subparsers(dest="group")
    register(sub.add_parser("map"), NanoSettings())
    return parser.parse_args(["map"] + args)


def _dummy_frame(h=480, w=640) -> np.ndarray:
    return np.zeros((h, w, 3), dtype=np.uint8)


def _imu_sample(t_ns, gyro=(0.1, 0.2, 0.3), acc=(9.0, -1.0, -1.5)):
    from lib.imu import ImuSample

    return ImuSample(t_ns, gyro, acc)


class _FakeImuReader:
    """drain() hands out queued batches, then nothing (or raises, if fail_after)."""

    def __init__(self, batches, fail_after=None):
        self._batches = list(batches)
        self._fail_after = fail_after
        self._calls = 0
        self.started = False
        self.stopped = False

    def start(self):
        self.started = True

    def drain(self):
        self._calls += 1
        if self._fail_after is not None and self._calls > self._fail_after:
            raise RuntimeError("IMU reader process failed")
        return self._batches.pop(0) if self._batches else []

    def stop(self):
        self.stopped = True

    def stats(self):
        from lib.imu import ImuStats

        return ImuStats(0, 0.0, 0.0, 0.0, 0.0, 0.0, 0, 0)


class TestSlamGyroAidFlag:
    def test_default_is_off(self):
        assert _parse(["slam"]).gyro_aid is False

    def test_flag_turns_it_on(self):
        assert _parse(["slam", "--gyro-aid"]).gyro_aid is True

    def test_config_default_is_off(self):
        from lib.map.slam import SlamConfig

        cfg = SlamConfig(config_path=str(PROJECT_ROOT_PATH / "config/models/slam.yaml"))
        assert cfg.gyro_aid is False

    @patch("lib.map.slam.SlamMapper")
    def test_dispatch_passes_gyro_aid(self, mock_impl_cls):
        from commands.mapping import _run_slam

        _run_slam(_parse(["slam", "--gyro-aid"]))
        assert mock_impl_cls.call_args[1]["gyro_aid"] is True
        mock_impl_cls.return_value.run.assert_called_once()


class TestGyroFeed:
    def test_shift_moves_imu_stamps_later_and_splits_at_the_frame(self):
        from lib.map.gyro_feed import GyroFeed

        # shift -18.4 ms: IMU stamps move +18.4 ms
        reader = _FakeImuReader([[_imu_sample(1_000_000_000), _imu_sample(1_010_000_000)]])
        feed = GyroFeed(reader, time_shift_ms=-18.4)

        first = feed.samples_until(1_020_000_000)  # 1.0184 s <= 1.02 s < 1.0284 s
        assert first.shape == (1, 7)
        assert first[0, 6] == pytest.approx(1.0184)
        second = feed.samples_until(1_030_000_000)  # the held-back sample
        assert second.shape == (1, 7)
        assert second[0, 6] == pytest.approx(1.0284)
        assert feed.samples_sent == 2

    def test_columns_are_acc_then_gyro_then_seconds(self):
        from lib.map.gyro_feed import GyroFeed

        reader = _FakeImuReader([[_imu_sample(5_000_000_000, gyro=(1, 2, 3), acc=(4, 5, 6))]])
        out = GyroFeed(reader, time_shift_ms=0.0).samples_until(5_000_000_000)
        assert out.dtype == np.float64
        assert out[0].tolist() == pytest.approx([4, 5, 6, 1, 2, 3, 5.0])

    def test_no_samples_gives_an_empty_n_by_7_array(self):
        from lib.map.gyro_feed import GyroFeed

        out = GyroFeed(_FakeImuReader([]), time_shift_ms=-18.4).samples_until(1)
        assert out.shape == (0, 7)

    def test_reader_failure_is_logged_once_and_slam_keeps_going(self):
        from lib.map.gyro_feed import GyroFeed

        reader = _FakeImuReader([[_imu_sample(1_000_000_000)]], fail_after=1)
        feed = GyroFeed(reader, time_shift_ms=0.0)
        assert feed.samples_until(2_000_000_000).shape == (1, 7)
        assert feed.samples_until(3_000_000_000).shape == (0, 7)  # drain() raised
        assert feed.failed
        assert feed.samples_until(4_000_000_000).shape == (0, 7)  # not called again
        assert reader._calls == 2

    def test_read_time_shift_from_settings(self, tmp_path):
        from lib.map.gyro_feed import read_time_shift_ms

        settings = tmp_path / "s.yaml"
        settings.write_text("%YAML:1.0\n---\nGyroAid.TimeShiftMs: -18.4\n", encoding="utf-8")
        assert read_time_shift_ms(settings) == pytest.approx(-18.4)

    def test_missing_time_shift_raises(self, tmp_path):
        from lib.map.gyro_feed import read_time_shift_ms

        settings = tmp_path / "s.yaml"
        settings.write_text("%YAML:1.0\n---\nGyroAid.Enabled: 1\n", encoding="utf-8")
        with pytest.raises(ValueError, match="GyroAid.TimeShiftMs"):
            read_time_shift_ms(settings)

    def test_bundled_gyro_config_has_the_keys(self):
        import cv2

        from lib.map.gyro_feed import read_time_shift_ms

        settings = PROJECT_ROOT_PATH / "config/models/orbslam3_mono_gyro.yaml"
        assert read_time_shift_ms(settings) == pytest.approx(-18.4)
        fs = cv2.FileStorage(str(settings), cv2.FILE_STORAGE_READ)
        assert fs.getNode("GyroAid.Enabled").real() == 1
        assert fs.getNode("GyroAid.UpAxis").size() == 3
        assert fs.getNode("Tbc").mat().shape == (4, 4)
        fs.release()


class TestSlamGyroAid:
    def _mapper(self, gyro_aid=True):
        from lib.map.slam import SlamMapper

        mapper = SlamMapper(
            config_path=str(PROJECT_ROOT_PATH / "config/models/slam.yaml"), gyro_aid=gyro_aid
        )
        mapper._backend = "orbslam3"
        mapper._slam = MagicMock()
        mapper._slam.get_tracking_state.return_value = 2
        if gyro_aid:  # as _load_orbslam3() sets it up
            from lib.map.gyro_feed import GyroFeed

            mapper._gyro_feed = GyroFeed(_FakeImuReader([]), time_shift_ms=-18.4)
        return mapper

    def test_load_rejects_gyro_aid_with_orbslam2(self, tmp_path):
        from lib.map.slam import SlamConfig, SlamMapper

        cfg_file = tmp_path / "slam.yaml"
        cfg_file.write_text("backend: orbslam2\n", encoding="utf-8")
        mapper = SlamMapper(**SlamConfig(config_path=str(cfg_file), gyro_aid=True).dict())
        with pytest.raises(ValueError, match="orbslam3"):
            mapper._load()

    def test_frame_goes_in_with_monotonic_time_and_imu_samples(self):
        from lib.map.gyro_feed import GyroFeed

        mapper = self._mapper()
        mapper._gyro_feed = GyroFeed(
            _FakeImuReader([[_imu_sample(1_000_000_000)]]), time_shift_ms=0.0
        )
        gray = np.zeros((480, 640), dtype=np.uint8)

        state = mapper._process_frame_orbslam3(gray, 1700000000.0, 2_000_000_000)

        mapper._slam.process_image_mono.assert_not_called()
        args = mapper._slam.process_image_imu_mono.call_args[0]
        assert args[0] is gray
        assert args[1] == pytest.approx(2.0)  # CLOCK_MONOTONIC s, not the wall time
        assert args[2] == ""
        assert args[3].shape == (1, 7)
        assert state == 2

    def test_without_gyro_aid_frames_go_in_as_before(self):
        mapper = self._mapper(gyro_aid=False)
        gray = np.zeros((480, 640), dtype=np.uint8)
        mapper._process_frame_orbslam3(gray, 123.456, None)
        mapper._slam.process_image_mono.assert_called_once_with(gray, 123.456, "")
        mapper._slam.process_image_imu_mono.assert_not_called()

    def test_check_passes_when_the_fork_reports_it_on(self):
        mapper = self._mapper()
        mapper._slam.get_gyro_aid_enabled.return_value = True
        mapper._check_gyro_aid(PROJECT_ROOT_PATH / "config/models/orbslam3_mono_gyro.yaml")

    def test_check_fails_when_it_stayed_off(self):
        mapper = self._mapper()
        mapper._slam.get_gyro_aid_enabled.return_value = False
        with pytest.raises(RuntimeError, match="gyro aid"):
            mapper._check_gyro_aid(PROJECT_ROOT_PATH / "config/models/orbslam3_mono_gyro.yaml")

    def test_check_fails_on_an_older_build(self):
        mapper = self._mapper()
        mapper._slam = MagicMock(spec=["get_tracking_state"])
        with pytest.raises(RuntimeError, match="gyro-aided-mono"):
            mapper._check_gyro_aid(PROJECT_ROOT_PATH / "config/models/orbslam3_mono_gyro.yaml")

    def test_stop_feed_stops_the_reader(self):
        from lib.map.gyro_feed import GyroFeed

        mapper = self._mapper()
        reader = _FakeImuReader([])
        mapper._gyro_feed = GyroFeed(reader, time_shift_ms=0.0)
        mapper._slam.get_gyro_aided_frames.return_value = 3
        mapper._stop_gyro_feed()
        assert reader.stopped

    def test_stop_feed_without_gyro_aid_does_nothing(self):
        mapper = self._mapper(gyro_aid=False)
        mapper._stop_gyro_feed()  # no feed: no error

    def test_run_uses_buffer_timestamps_and_stops_the_imu(self):
        from lib.map.gyro_feed import GyroFeed

        mapper = self._mapper()
        reader = _FakeImuReader([])
        cam = MagicMock()
        cam.read_stamped.side_effect = [
            (_dummy_frame(), 1_000_000_000),
            KeyboardInterrupt(),
        ]

        def fake_load():  # what _load_orbslam3() sets up with --gyro-aid
            mapper._gyro_feed = GyroFeed(reader, time_shift_ms=0.0)
            mapper._gyro_feed.start()

        with patch.object(mapper, "_load", side_effect=fake_load), patch.object(
            mapper, "_open_camera", return_value=cam
        ) as open_camera, patch.object(mapper, "_start_teleop_thread"), patch.object(
            mapper, "_close_camera"
        ):
            mapper._config.stream = False
            mapper.run()

        assert open_camera.call_args[1]["timestamps"] == "pts"
        cam.read.assert_not_called()
        assert reader.started and reader.stopped
        assert mapper._slam.process_image_imu_mono.call_args[0][1] == pytest.approx(1.0)
