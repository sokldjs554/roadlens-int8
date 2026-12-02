import csv
import json
import subprocess
import sys

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")


def run_video(source, output, *flags):
    return subprocess.run(
        [sys.executable, "-m", "src.video", str(source), str(output), *flags],
        capture_output=True, text=True,
    )


def test_video_cli_real_models_and_paired_frame_log(tmp_path):
    source = tmp_path / "sample.mp4"
    writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*"mp4v"), 12, (64, 48))
    assert writer.isOpened()
    try:
        for level in (25, 100, 160, 230):
            writer.write(np.full((48, 64, 3), level, dtype=np.uint8))
    finally:
        writer.release()

    output = tmp_path / "comparison"
    result = run_video(source, output, "--max-frames", "3")
    assert result.returncode == 0, result.stderr
    summary = json.loads((output / "summary.json").read_text())
    rows = list(csv.DictReader((output / "frames.csv").open()))
    assert [int(row["frame"]) for row in rows] == [0, 1, 2]
    assert [row["first_model"] for row in rows] == ["fp32", "int8", "fp32"]
    assert summary["frames"] == 3
    assert summary["source_fps"] == 12
    assert summary["stop_reason"] == "frame_limit"
    assert len(summary["model_sha256"]["int8"]) == 64
    for row in rows:
        assert float(row["pair_ms"]) >= sum(float(row[key]) for key in (
            "preprocess_ms", "fp32_invoke_ms", "int8_invoke_ms"))
        assert 0 <= int(row["different_pixels"]) <= 192 * 64
    capture = cv2.VideoCapture(str(output / "comparison.mp4"))
    try:
        assert capture.get(cv2.CAP_PROP_FRAME_COUNT) == 3
        assert capture.read()[0]
    finally:
        capture.release()
    assert run_video(source, output).returncode != 0
    assert json.loads((output / "summary.json").read_text()) == summary


def test_invalid_input_leaves_no_output(tmp_path):
    source = tmp_path / "invalid.mp4"
    source.write_bytes(b"not a video")
    output = tmp_path / "comparison"
    result = run_video(source, output)
    assert result.returncode != 0
    assert "Cannot open input video" in result.stderr
    assert not output.exists()
