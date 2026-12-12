"""Measure indexing throughput (frames/sec) of the VidSearch pipeline, per device (issue #10).

Synthesizes a small sample video with OpenCV into a temp dir - or uses ``--video`` - and
indexes it through the real VidSearch pipeline once per device, timing ``add_video``
end-to-end (frame extraction, encoding and index insertion). Model-load time is measured
separately and never mixed into the frames/sec number. The first run downloads the
encoder model (open_clip) and caches it; set ``VIDSEARCH_CACHE`` (or ``--cache-dir``) to
keep it out of your home directory.

    python benchmarks/bench.py                     # auto: cuda / mps when available, else cpu
    python benchmarks/bench.py --device cpu cuda   # explicit device list
    python benchmarks/bench.py --video clip.mp4 --fps 2 --batch-size 64

Output is a Markdown table on stdout; progress goes to stderr. Devices whose hardware is
not present are skipped with a note, like ``search_latency.py`` skips missing extras.
"""
import argparse
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

DEFAULT_DURATION = 60  # seconds of synthesized video (60 sampled frames at --fps 1)
DEFAULT_SIZE = (640, 360)
DEFAULT_FPS = 1.0
DEFAULT_BATCH_SIZE = 32
KNOWN_DEVICES = ("cpu", "cuda", "mps")


def synthesize_video(path: str, duration: float, size: Sequence[int], out_fps: float = 30.0) -> int:
    """Write a synthetic MJPG video (a moving colour gradient) to `path`; return the frame count.

    The content does not matter for timing, but frames that actually change keep this
    representative of real footage and safe to combine with future dedup features.
    """
    import cv2

    width, height = int(size[0]), int(size[1])
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), out_fps, (width, height))
    if not writer.isOpened():
        raise SystemExit(f"OpenCV could not write the synthetic video to {path}")
    total = max(1, int(duration * out_fps))
    ramp = np.linspace(0, 255, width, dtype=np.uint8)
    try:
        for i in range(total):
            shift = np.uint8((i * 7) % 256)
            chan_r = np.tile((ramp + shift), (height, 1))
            chan_g = np.tile(ramp[::-1], (height, 1))
            chan_b = np.full((height, width), 128, dtype=np.uint8)
            writer.write(cv2.merge([chan_r, chan_g, chan_b]))
    finally:
        writer.release()
    return total


def validate_devices(requested: Sequence[str]) -> None:
    """Reject unknown device names with a clear error, without touching torch (cheap first check)."""
    for name in requested:
        if name not in KNOWN_DEVICES + ("auto",):
            raise SystemExit(f"unknown device {name!r}; expected one of: auto, {', '.join(KNOWN_DEVICES)}")


def available_devices(requested: Sequence[str]) -> List[str]:
    """Filter `requested` devices down to the ones this machine can actually run.

    `cpu` always works; `cuda` and `mps` need present hardware. The special name `auto`
    resolves to the fastest available device (cuda, then mps, then cpu). Unknown names
    exit with a clear error instead of silently benchmarking nothing.
    """
    validate_devices(requested)
    try:
        import torch
    except ImportError:
        raise SystemExit(
            "torch is required to detect benchmark devices; install vidsearch first (pip install -e .)"
        ) from None
    devices: List[str] = []
    for name in requested:
        if name == "cpu" or (name == "cuda" and torch.cuda.is_available()) or (
            name == "mps" and torch.backends.mps.is_available()
        ):
            devices.append(name)
        elif name == "auto":
            if torch.cuda.is_available():
                devices.append("cuda")
            elif torch.backends.mps.is_available():
                devices.append("mps")
            else:
                devices.append("cpu")
        else:
            print(f"Skipping {name}: hardware not available on this machine", file=sys.stderr)
    return devices


def bench_device(
    device: str, video: str, encoder: str, model: Optional[str], pretrained: Optional[str],
    fps: float, batch_size: int, cache_dir: Optional[str],
) -> Dict[str, float]:
    """Construct VidSearch on `device` and time indexing `video`; returns one result row.

    `load` is the model-construction time (weights come from cache after the first run),
    `wall` is the `add_video` time; `rate` is indexed frames / `wall` and deliberately
    excludes the model load.
    """
    from vidsearch.core import VidSearch

    kw: Dict[str, str] = {"device": device}
    if model:
        kw["model"] = model
    if pretrained:
        kw["pretrained"] = pretrained

    start = time.perf_counter()
    vs = VidSearch(encoder=encoder, fps=fps, batch_size=batch_size, encoder_kw=kw)
    load = time.perf_counter() - start

    start = time.perf_counter()
    n_frames = vs.add_video(video, verbose=False)
    wall = time.perf_counter() - start
    return {"device": device, "encoder": encoder, "frames": n_frames, "load": load,
            "wall": wall, "rate": n_frames / wall if wall else 0.0}


def format_table(rows: List[Dict]) -> str:
    """Render result rows as a Markdown table, one row per device."""
    lines = [
        "| Device | Encoder | Frames | Model load (s) | Indexing (s) | Frames/sec |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for r in rows:
        lines.append(
            f"| {r['device']} | {r['encoder']} | {r['frames']} | {r['load']:.1f} | {r['wall']:.1f} | {r['rate']:.2f} |"
        )
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> None:
    """Parse arguments, benchmark every requested device and print a Markdown table."""
    p = argparse.ArgumentParser(description="Indexing speed (frames/sec) of the VidSearch pipeline, per device.")
    p.add_argument("--device", nargs="+", default=["auto"], help="devices to benchmark: auto, cpu, cuda, mps")
    p.add_argument("--encoder", default="siglip", help="encoder plugin to benchmark (default: siglip)")
    p.add_argument("--model", default=None, help="encoder model tag (passed through to the encoder)")
    p.add_argument("--pretrained", default=None, help="encoder pretrained tag (passed through to the encoder)")
    p.add_argument("--video", default=None, help="index this file instead of a synthesized sample video")
    p.add_argument("--duration", type=float, default=DEFAULT_DURATION,
                   help=f"seconds of synthesized video (default: {DEFAULT_DURATION})")
    p.add_argument("--size", default="x".join(map(str, DEFAULT_SIZE)),
                   help="synthetic video size as WIDTHxHEIGHT (default: 640x360)")
    p.add_argument("--fps", type=float, default=DEFAULT_FPS,
                   help=f"sampling rate: frames indexed per video second (default: {DEFAULT_FPS:g})")
    p.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE,
                   help=f"frames encoded per batch (default: {DEFAULT_BATCH_SIZE})")
    p.add_argument("--cache-dir", default=None, help="where to cache the encoder model")
    args = p.parse_args(argv)

    if args.duration <= 0 and not args.video:
        raise SystemExit("--duration must be > 0 when no --video is given")
    if args.fps <= 0 or args.batch_size < 1:
        raise SystemExit("--fps must be > 0 and --batch-size must be >= 1")
    try:
        width, height = (int(v) for v in args.size.lower().split("x"))
        if width < 16 or height < 16:
            raise ValueError
    except ValueError:
        raise SystemExit(f"--size must be WIDTHxHEIGHT with both >= 16, got {args.size!r}") from None
    validate_devices(args.device)  # name check before any hardware detection or video work

    devices = available_devices(args.device)
    if not devices:
        raise SystemExit("no requested device is available on this machine")

    rows = []
    for device in devices:
        if args.video:
            video = args.video
            cleanup = None
        else:
            fd, video = tempfile.mkstemp(prefix="vidsearch-bench-", suffix=".avi")
            Path(video).unlink(missing_ok=True)  # VideoWriter creates its own file
            cleanup = video
        try:
            if not args.video:
                print(f"synthesizing {args.duration:g}s sample for {device} ...", file=sys.stderr, flush=True)
                synthesize_video(video, args.duration, (width, height))
            print(f"indexing on {device} ...", file=sys.stderr, flush=True)
            row = bench_device(device, video, args.encoder, args.model, args.pretrained,
                               args.fps, args.batch_size, args.cache_dir)
            print(f"{row['encoder']} on {device}: {row['frames']} frames in {row['wall']:.1f} s "
                  f"-> {row['rate']:.2f} frames/s (model load {row['load']:.1f} s)",
                  file=sys.stderr, flush=True)
            rows.append(row)
        finally:
            if cleanup:
                Path(cleanup).unlink(missing_ok=True)
    print(format_table(rows))


if __name__ == "__main__":
    main()
