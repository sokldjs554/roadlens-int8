"""Compare RoadLens FP32 and INT8 on matching frames of a local video."""
import argparse
import csv
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import shutil
import sys
from time import perf_counter_ns

import numpy as np
from PIL import Image

from .bench import CUTOFF
from .data import HEIGHT, WIDTH
from .infer import ART
from .runtime import InferenceError, ModelError, RoadRuntime

MODELS = ("fp32", "int8")
TIMES = ("decode_ms", "preprocess_ms", "fp32_invoke_ms", "int8_invoke_ms", "pair_ms")
FIELDS = ("frame", "first_model", *TIMES, "different_pixels", "over_source_budget")
PANEL_HEIGHT = 150
PANEL = (384, 128)
WINDOW = "RoadLens | Q to stop"


def overlay(cv2, base, mask):
    selected = cv2.resize(mask.astype(np.uint8), PANEL, interpolation=cv2.INTER_NEAREST).astype(bool)
    shown = base.copy()
    shown[selected] = 0.45 * shown[selected] + 0.55 * np.array([90, 220, 40])
    return shown


def draw_frame(cv2, frame, bgr, masks, timings):
    base = cv2.resize(bgr, PANEL)
    result = np.zeros((PANEL_HEIGHT, 3 * PANEL[0], 3), dtype=np.uint8)
    panels = (base, *(overlay(cv2, base, masks[name]) for name in MODELS))
    captions = (
        f"Frame {frame} | paired {timings['pair_ms']:.2f} ms",
        f"FP32 invoke {timings['fp32_invoke_ms']:.2f} ms",
        f"INT8 invoke {timings['int8_invoke_ms']:.2f} ms",
    )
    for i, (panel, caption) in enumerate(zip(panels, captions)):
        start = i * PANEL[0]
        result[22:, start:start + PANEL[0]] = panel
        cv2.putText(result, caption, (start + 8, 16), cv2.FONT_HERSHEY_SIMPLEX,
                    0.46, (245, 245, 245), 1, cv2.LINE_AA)
    return result


def compare_video(source, output, max_frames=None, preview=False):
    import cv2

    if not source.is_file():
        raise ValueError("Input must be a local video file")
    if output.exists():
        raise FileExistsError(f"Output already exists: {output}")
    if max_frames is not None and max_frames < 1:
        raise ValueError("--max-frames must be positive")
    if preview and sys.platform.startswith("linux") and not (
            os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
        raise ValueError("--preview needs a desktop session; run without it to save the video")
    capture = cv2.VideoCapture(str(source))
    writer = None
    created = False
    finished = False
    window_open = False
    try:
        if not capture.isOpened():
            raise ValueError("Cannot open input video")
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError("Input video does not report a positive frame rate")
        paths = {name: ART / f"{name}.tflite" for name in MODELS}
        runtimes = {name: RoadRuntime(path) for name, path in paths.items()}
        warmup = np.zeros((HEIGHT, WIDTH, 3), dtype=np.float32)
        for runtime in runtimes.values():
            for _ in range(20):
                runtime.predict(warmup)
        output.mkdir(parents=True, exist_ok=False)
        created = True
        writer = cv2.VideoWriter(str(output / "comparison.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                                 fps, (3 * PANEL[0], PANEL_HEIGHT))
        if not writer.isOpened():
            raise ValueError("Cannot encode comparison.mp4 with this OpenCV build")
        if preview:
            cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
            window_open = True

        frame, over_budget, different = 0, 0, 0
        series = {key: [] for key in TIMES}
        stop_reason = "input_ended"
        with (output / "frames.csv").open("w", newline="", encoding="utf-8") as stream:
            log = csv.DictWriter(stream, fieldnames=FIELDS)
            log.writeheader()
            while max_frames is None or frame < max_frames:
                decode_started = perf_counter_ns()
                ok, bgr = capture.read()
                started = perf_counter_ns()
                if not ok:
                    break
                image = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
                rgb = np.asarray(image.resize((WIDTH, HEIGHT), Image.Resampling.BILINEAR),
                                 dtype=np.float32) / 255.0
                rgb.setflags(write=False)
                prepared = perf_counter_ns()
                order = MODELS if frame % 2 == 0 else MODELS[::-1]
                masks = {}
                times = dict(decode_ms=(started - decode_started) / 1e6,
                             preprocess_ms=(prepared - started) / 1e6)
                for name in order:
                    prediction, invoked = runtimes[name].predict(rgb)
                    masks[name] = prediction >= CUTOFF
                    times[f"{name}_invoke_ms"] = invoked / 1e6
                changed = int(np.count_nonzero(masks["fp32"] != masks["int8"]))
                times["pair_ms"] = (perf_counter_ns() - started) / 1e6
                late = int(times["decode_ms"] + times["pair_ms"] > 1000 / fps)
                over_budget += late
                different += changed
                for key in TIMES:
                    series[key].append(times[key])
                log.writerow(dict(frame=frame, first_model=order[0], **times,
                                  different_pixels=changed, over_source_budget=late))
                video_frame = draw_frame(cv2, frame, bgr, masks, times)
                writer.write(video_frame)
                frame += 1
                if preview:
                    cv2.imshow(WINDOW, video_frame)
                    if (cv2.waitKey(1) & 255 == ord("q")
                            or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1):
                        stop_reason = "preview_stopped"
                        break
            else:
                stop_reason = "frame_limit"
        if not frame:
            raise ValueError("No decodable frames")
        writer.release()
        writer = None
        report = dict(frames=frame, source_fps=fps, stop_reason=stop_reason,
                      source_name=source.name, opencv=cv2.__version__, model_threads=1,
                      warmup_calls_per_model=20,
                      model_sha256={name: sha256(path.read_bytes()).hexdigest()
                                    for name, path in paths.items()},
                      over_source_budget=over_budget, different_pixels_total=different,
                      timings_ms={key: {"p50": float(np.percentile(values, 50)),
                                        "p95": float(np.percentile(values, 95))}
                                  for key, values in series.items()})
        (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        finished = True
        return report
    finally:
        capture.release()
        if writer is not None:
            writer.release()
        if window_open:
            cv2.destroyAllWindows()
        if created and not finished:
            shutil.rmtree(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("output", type=Path, help="New directory for MP4 and timing logs")
    parser.add_argument("--max-frames", type=int)
    parser.add_argument("--preview", action="store_true", help="Show frames while processing (GUI required)")
    args = parser.parse_args()
    try:
        import cv2
    except ImportError:
        parser.exit(1, "roadlens: install the video dependency: pip install -r requirements-video.txt\n")
    try:
        print(json.dumps(compare_video(args.video, args.output, args.max_frames, args.preview)))
    except (OSError, ValueError, ModelError, InferenceError, cv2.error) as error:
        parser.exit(1, f"roadlens: {error}\n")


if __name__ == "__main__":
    main()
