"""
Tests for helpers/shift_imu_time.py.

Run with:
    pytest tests/helpers/ -v
"""

import json

from helpers import shift_imu_time as st

_HEADER = "#timestamp [ns],w_x,w_y,w_z,a_x,a_y,a_z"
_ROWS = ["1000000000,0.1,-0.2,0.3,9.81,0.1,-0.2", "1005000000,0.0,0.0,0.5,9.80,0.0,0.0"]


def _make(root, meta=None, camera=True):
    (root / "mav0/imu0").mkdir(parents=True)
    (root / "mav0/imu0/data.csv").write_text("\n".join([_HEADER] + _ROWS) + "\n")
    if camera:
        (root / "mav0/cam0").mkdir()
    if meta is not None:
        (root / "meta.json").write_text(json.dumps(meta))
    return root


def _rows(root, name="data.csv"):
    return [
        line.split(",")
        for line in (root / "mav0/imu0" / name).read_text().splitlines()
        if not line.startswith("#")
    ]


class TestShiftRecording:
    def test_negative_kalibr_shift_moves_imu_later(self, tmp_path):
        root = _make(tmp_path, meta={})
        st.shift_recording(root, -18.4)
        assert [r[0] for r in _rows(root)] == ["1018400000", "1023400000"]

    def test_only_timestamps_change(self, tmp_path):
        root = _make(tmp_path, meta={})
        st.shift_recording(root, -18.4)
        assert [r[1:] for r in _rows(root)] == [r.split(",")[1:] for r in _ROWS]
        assert (root / "mav0/imu0/data.csv").read_text().startswith(_HEADER)

    def test_keeps_original_and_notes_meta(self, tmp_path):
        root = _make(tmp_path, meta={"imu": {"samples": 2}})
        st.shift_recording(root, -18.4)
        assert _rows(root, "data_unshifted.csv") == [r.split(",") for r in _ROWS]
        meta = json.loads((root / "meta.json").read_text())
        assert meta["time_shift"]["imu_offset_ns"] == 18400000
        assert meta["time_shift"]["kalibr_shift_ms"] == -18.4
        assert meta["imu"]["samples"] == 2

    def test_never_applied_twice(self, tmp_path):
        root = _make(tmp_path, meta={})
        st.shift_recording(root, -18.4)
        assert "already shifted" in st.shift_recording(root, -18.4)
        assert _rows(root)[0][0] == "1018400000"

    def test_skips_imu_only_recordings(self, tmp_path):
        root = _make(tmp_path, meta={}, camera=False)
        assert "IMU-only" in st.shift_recording(root, -18.4)
        assert not (root / "mav0/imu0/data_unshifted.csv").exists()

    def test_missing_dataset(self, tmp_path):
        assert "not found" in st.shift_recording(tmp_path, -18.4)


class TestMain:
    def test_default_is_kalibr_calib01(self, tmp_path):
        root = _make(tmp_path / "seq", meta={})
        assert st.main([str(root)]) == 0
        assert _rows(root)[0][0] == str(1000000000 + 18400000)

    def test_custom_shift(self, tmp_path):
        root = _make(tmp_path / "seq", meta={})
        assert st.main(["--shift-ms", "5", str(root)]) == 0
        assert _rows(root)[0][0] == str(1000000000 - 5000000)
