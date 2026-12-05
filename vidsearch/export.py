"""Cut short clips around search hits using ffmpeg."""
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
