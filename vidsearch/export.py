"""Cut short clips around search hits using ffmpeg, plus CSV/SRT result exports."""
import csv
import os
import shutil
import subprocess
from typing import List


def ensure_ffmpeg() -> str:
    """Return the path to ffmpeg, or exit with a clear message if it is not installed."""
    path = shutil.which("ffmpeg")
    if not path:
        raise SystemExit("ffmpeg not found: install it to use --export")
    return path


def write_csv(results: List[dict], out_path: str) -> str:
    """Write search results as CSV (rank, time, start, video, source, score, text); return the path."""
    parent = os.path.dirname(out_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    fields = ["rank", "time", "start", "video", "source", "score", "text"]
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for rank, r in enumerate(results, 1):
            writer.writerow(
                {
                    "rank": rank,
                    "time": r.get("time", ""),
                    "start": r.get("t", 0.0),
                    "video": r.get("video", ""),
                    "source": r.get("source", "visual"),
                    "score": r.get("score", 0.0),
                    "text": r.get("text", ""),
                }
            )
    return out_path


def _srt_ts(sec: float) -> str:
    """Format seconds as an SRT timestamp: HH:MM:SS,mmm."""
    ms = int(round(max(0.0, sec) * 1000))
    h, rem = divmod(ms, 3_600_000)
    m, rem = divmod(rem, 60_000)
    s, ms = divmod(rem, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def write_srt(results: List[dict], out_path: str, span: float = 3.0) -> str:
    """Write each hit as an SRT entry spanning +/-`span` seconds around it; return the path.

    The entries double as chapter markers for video players that read SRT files.
    """
    parent = os.path.dirname(out_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    entries = []
    for rank, r in enumerate(results, 1):
        t = float(r.get("t", 0.0))
        label = os.path.basename(r.get("video", "")) or str(r.get("video", ""))
        text = f"{label} - score {float(r.get('score', 0.0)):.4f}"
        if r.get("text"):
            text += f' "{r["text"]}"'
        entries.append(f"{rank}\n{_srt_ts(t - span)} --> {_srt_ts(t + span)}\n{text}\n")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(entries))
    return out_path


def export_clips(results: List[dict], out_dir: str, pad: float = 3.0) -> List[str]:
    """Cut a clip of `pad` seconds before and after each search hit into `out_dir`; return the written paths."""
    ffmpeg = ensure_ffmpeg()
    os.makedirs(out_dir, exist_ok=True)
    paths = []
    for rank, r in enumerate(results, 1):
        video = r["video"]
        if not os.path.isfile(video):
            raise SystemExit(f"File not found: {video}")
        start = max(0.0, r["t"] - pad)
        duration = r["t"] - start + pad
        stem = os.path.splitext(os.path.basename(video))[0]
        out = os.path.join(out_dir, f"{rank:02d}_{stem}_{int(r['t'])}s.mp4")
        cmd = [ffmpeg, "-nostdin", "-y", "-loglevel", "error", "-ss", f"{start:.2f}", "-i", video]
        cmd += ["-t", f"{duration:.2f}", out]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            reason = (proc.stderr.strip().splitlines() or ["unknown error"])[-1]
            raise SystemExit(f"ffmpeg failed on {os.path.basename(video)}: {reason}")
        paths.append(out)
    return paths
