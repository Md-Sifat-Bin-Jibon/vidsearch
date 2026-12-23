"""Environment and index metadata diagnostics that do not download a model."""
import importlib.util
import json
import os
import platform
import shutil
import subprocess
import sys
from typing import Dict, List, Optional

from . import __version__
from .index_settings import check_consistency

# Extra name (see [project.optional-dependencies] in pyproject.toml) -> module that proves it is installed.
# Add a line here when a new extra is added.
EXTRAS = {
    "pyav": "av",
    "scene": "scenedetect",
    "faiss": "faiss",
    "chroma": "chromadb",
    "lancedb": "lancedb",
    "speech": "faster_whisper",
    "ocr": "easyocr",
    "yt": "yt_dlp",
    "completion": "argcomplete",
    "app": "gradio",
    "watch": "watchdog",
}


def _has_module(name: str) -> bool:
    """True if `name` can be imported, checked without importing it (None in sys.modules means blocked)."""
    if name in sys.modules:
        return sys.modules[name] is not None
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


def torch_info() -> Optional[dict]:
    """None if torch is absent, {"error": ...} if discovery/import/probing fails, else its facts."""
    try:
        if "torch" in sys.modules:
            torch = sys.modules["torch"]
            if torch is None:
                return None
        else:
            if importlib.util.find_spec("torch") is None:
                return None
            torch = importlib.import_module("torch")
        cuda = bool(torch.cuda.is_available())
        mps = getattr(torch.backends, "mps", None)
        return {
            "version": str(torch.__version__),
            "cuda_build": getattr(torch.version, "cuda", None),
            "cuda": cuda,
            "cuda_device": torch.cuda.get_device_name(0) if cuda else None,
            "mps": bool(mps and mps.is_available()),
        }
    except Exception as e:  # a broken torch install must be reported, not crash the diagnostics
        return {"error": f"{type(e).__name__}: {e}"}


def ffmpeg_info() -> Dict[str, Optional[str]]:
    """Where ffmpeg is on PATH and the version it reports (None if it cannot be run or read)."""
    path = shutil.which("ffmpeg")
    version = None
    if path:
        try:
            out = subprocess.run([path, "-version"], capture_output=True, timeout=10).stdout or b""
            if isinstance(out, bytes):
                first = out.split(b"\n", 1)[0].rstrip(b"\r")
                try:
                    words = first.decode("utf-8").split()
                except UnicodeDecodeError:
                    words = []
            else:
                words = (out.splitlines() or [""])[0].split()
            if words[:2] == ["ffmpeg", "version"] and len(words) > 2:
                version = words[2]
        except (OSError, subprocess.SubprocessError, UnicodeDecodeError):
            pass
    return {"path": path, "version": version}


def extras_status() -> Dict[str, bool]:
    """Which optional extras are installed (looked up without importing them)."""
    status: Dict[str, bool] = {}
    for name, module in EXTRAS.items():
        try:
            status[name] = _has_module(module)
        except Exception:
            status[name] = False
    return status


def hf_cache_dir() -> str:
    """The model cache folder: VIDSEARCH_CACHE if set, else the Hugging Face hub cache."""
    vidsearch_cache = os.environ.get("VIDSEARCH_CACHE")
    if vidsearch_cache:
        return os.path.join(os.path.expanduser(vidsearch_cache), "open_clip")
    explicit = os.environ.get("HF_HUB_CACHE")
    if explicit:
        return os.path.expanduser(explicit)
    hf_home = os.environ.get("HF_HOME")
    if hf_home:
        return os.path.join(os.path.expanduser(hf_home), "hub")
    base = os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache")
    return os.path.join(os.path.expanduser(base), "huggingface", "hub")


def dir_size(path: str) -> Optional[int]:
    """Total bytes of the regular files under `path`, or None if it does not exist.

    Symlinks are skipped: the Hugging Face cache links every file in `snapshots/` to a real copy in `blobs/`,
    so following them would count each model twice.
    """
    if not os.path.isdir(path):
        return None
    total = 0
    for root, _, files in os.walk(path):
        for name in files:
            full = os.path.join(root, name)
            if os.path.islink(full):
                continue
            try:
                total += os.path.getsize(full)
            except OSError:
                pass
    return total


def collect() -> dict:
    """Gather every fact the report shows."""
    cache = hf_cache_dir()
    return {
        "version": __version__,
        "python": {"version": platform.python_version(), "executable": sys.executable},
        "platform": platform.platform(),
        "torch": torch_info(),
        "ffmpeg": ffmpeg_info(),
        "extras": extras_status(),
        "cache": {"path": cache, "bytes": dir_size(cache)},
    }


def json_info(info: dict) -> dict:
    """Map collect() facts to the stable machine-readable doctor schema (v1)."""
    torch = info["torch"]
    if torch is None:
        torch_status = "missing"
    elif torch.get("error"):
        torch_status = "broken"
    else:
        torch_status = "ok"
    torch_facts = torch if torch_status == "ok" else {}
    cuda = bool(torch_facts.get("cuda"))
    return {
        "schema_version": 1,
        "versions": {
            "vidsearch": info["version"],
            "python": info["python"]["version"],
            "torch": torch_facts.get("version"),
            "cuda_build": torch_facts.get("cuda_build"),
            "ffmpeg": info["ffmpeg"]["version"],
        },
        "torch_status": torch_status,
        "devices": {
            "cuda": cuda,
            "mps": bool(torch_facts.get("mps")),
            "cuda_device": torch_facts.get("cuda_device") if cuda else None,
        },
        "extras": {name: bool(info["extras"].get(name, False)) for name in EXTRAS},
        "cache": {"bytes": info["cache"]["bytes"]},
    }


def index_diagnostics(path: Optional[str]) -> List[str]:
    """Check the selected index's config, or the local index if it exists."""
    config_path = os.path.join(path or ".vidsearch", "config.json")
    try:
        with open(config_path) as f:
            config = json.load(f)
    except FileNotFoundError:
        return [] if path is None else [f"No index found at '{path}'."]
    except (OSError, ValueError) as exc:
        return [f"Could not read index config '{config_path}': {exc}"]
    if not isinstance(config, dict):
        return [f"Invalid index config '{config_path}'. Expected a JSON object."]
    return check_consistency(config).messages()


def _size(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if n < 1024 or unit == "TB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024.0


def render(info: dict) -> str:
    """Format `collect()` output as aligned text, with an install hint for every missing extra."""
    py = info["python"]
    rows = [
        ("vidsearch", info["version"]),
        ("python", f"{py['version']}  ({py['executable']})"),
        ("platform", info["platform"]),
    ]
    t = info["torch"]
    if t is None:
        rows.append(("torch", "not installed"))
    elif t.get("error"):
        rows.append(("torch", f"broken install: {t['error']}"))
    else:
        rows.append(("torch", t["version"]))
        cuda = f"available: {t['cuda_device']}" if t["cuda"] else "not available"
        if t.get("cuda_build"):
            cuda += f"  (torch built for CUDA {t['cuda_build']})"
        rows.append(("cuda", cuda))
        rows.append(("mps", "available" if t["mps"] else "not available"))
    ff = info["ffmpeg"]
    if ff["path"]:
        rows.append(("ffmpeg", f"{ff['version'] or 'found'}  ({ff['path']})"))
    else:
        rows.append(("ffmpeg", "not found  (needed for --export)"))
    cache = info["cache"]
    if cache["bytes"] is None:
        rows.append(("model cache", f"not found  ({cache['path']})"))
    else:
        rows.append(("model cache", f"{_size(cache['bytes'])}  ({cache['path']})"))

    lines = [f"{label:<16}{value}" for label, value in rows]
    lines.append("optional extras")
    for name, installed in info["extras"].items():
        status = "installed" if installed else f'missing    pip install "vidsearch[{name}]"'
        lines.append(f"  {name:<14}{status}")
    return "\n".join(lines)
