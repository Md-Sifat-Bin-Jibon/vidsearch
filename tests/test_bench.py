"""Offline tests for benchmarks/bench.py helpers (issue #10): Markdown table formatting,
synthetic video generation, argument validation and device filtering. No model downloads
and no GPU required."""
import sys
import types
from pathlib import Path

import cv2
import pytest

BENCH_DIR = Path(__file__).resolve().parent.parent / "benchmarks"
sys.path.insert(0, str(BENCH_DIR))

from bench import available_devices, format_table, main, synthesize_video, validate_devices  # noqa: E402


def _torch_stub(cuda: bool = False, mps: bool = False) -> types.ModuleType:
    mod = types.ModuleType("torch")
    mod.cuda = types.SimpleNamespace(is_available=lambda: cuda)
    mod.backends = types.SimpleNamespace(mps=types.SimpleNamespace(is_available=lambda: mps))
    return mod


def test_synthesize_video_round_trips_frame_count(tmp_path):
    video = tmp_path / "sample.avi"
    n = synthesize_video(str(video), duration=2.0, size=(64, 48), out_fps=10)
    assert n == 20
    cap = cv2.VideoCapture(str(video))
    readable = 0
    try:
        while cap.read()[0]:
            readable += 1
    finally:
        cap.release()
    assert readable == 20  # count actual frames: CAP_PROP_FRAME_COUNT is unreliable on headless builds


def test_synthesize_video_changes_content_between_frames(tmp_path):
    video = tmp_path / "sample.avi"
    synthesize_video(str(video), duration=1.0, size=(32, 32), out_fps=4)
    cap = cv2.VideoCapture(str(video))
    frames = []
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frames.append(frame)
    finally:
        cap.release()
    assert len(frames) == 4
    assert not (frames[0] == frames[-1]).all()  # the gradient moved between first and last frame


def test_format_table_aligns_columns_and_values():
    rows = [{"device": "cpu", "encoder": "siglip", "frames": 60, "load": 22.83, "wall": 12.841, "rate": 4.6824}]
    table = format_table(rows)
    lines = table.splitlines()
    assert lines[0].startswith("| Device |")
    assert lines[1] == "|---|---|---:|---:|---:|---:|"
    assert lines[2] == "| cpu | siglip | 60 | 22.8 | 12.8 | 4.68 |"


def test_available_devices_resolves_auto_to_cpu_without_accelerators(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", _torch_stub())
    assert available_devices(["auto"]) == ["cpu"]


def test_available_devices_picks_gpu_for_auto_and_skips_missing_hardware(monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "torch", _torch_stub(cuda=True))
    assert available_devices(["auto"]) == ["cuda"]
    monkeypatch.setitem(sys.modules, "torch", _torch_stub())
    assert available_devices(["cpu", "cuda"]) == ["cpu"]  # cuda skipped with a stderr note
    assert "Skipping cuda" in capsys.readouterr().err


def test_validate_devices_rejects_unknown_names_without_torch():
    # no torch stub needed: the name check is pure, which is what main() relies on
    with pytest.raises(SystemExit, match="unknown device"):
        validate_devices(["tpu"])


def test_main_validates_arguments_before_any_heavy_work():
    with pytest.raises(SystemExit, match="--duration"):
        main(["--duration", "0"])
    with pytest.raises(SystemExit, match="--size"):
        main(["--duration", "5", "--size", "10x10"])
    with pytest.raises(SystemExit, match="--fps"):
        main(["--duration", "5", "--fps", "0"])
    with pytest.raises(SystemExit, match="unknown device"):
        main(["--device", "tpu"])  # rejected by the pure name check, before torch is imported
