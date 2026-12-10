# PYTHON_ARGCOMPLETE_OK
import argparse
import json
import os
import sys
from urllib.request import pathname2url

os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
os.environ.setdefault("HF_HUB_VERBOSITY", "error")

from . import doctor
from .core import VidSearch, fmt_ts
from .export import ensure_ffmpeg, export_clips
from .registry import OCRS, TRANSCRIBERS, get
from .export import ensure_ffmpeg, export_clips, write_csv, write_srt
from .registry import ENCODERS, EXTRACTORS, INDEXES
from .report import write_html_report


def _use_utf8_output() -> None:
    """Switch stdout/stderr to UTF-8 so result bars, icons and non-Latin text never crash.

    On Windows, redirected or piped output defaults to the ANSI codepage (e.g. cp1252), which cannot encode them.
    """
    for stream in (sys.stdout, sys.stderr):
        encoding = (getattr(stream, "encoding", None) or "").lower().replace("-", "").replace("_", "")
        if encoding != "utf8" and hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")


def _offer(names):
    """Return a tab-completion callback that offers ``names`` (read when completing, so plugins are included)."""
    return lambda **_: sorted(names)


def _enable_completion(parser: argparse.ArgumentParser) -> None:
    """Answer shell tab-completion requests when the optional ``argcomplete`` package is installed."""
    try:
        import argcomplete
    except ImportError:
        return
    argcomplete.autocomplete(parser)


LOW_SCORE = 0.05  # below this, the best hit is unlikely to be what the user is looking for


def _osc8(uri: str, text: str) -> str:
    return f"\x1b]8;;{uri}\x1b\\{text}\x1b]8;;\x1b\\"


def _print_results(res, as_json: bool, links: bool = True):
    if as_json:
        print(json.dumps(res, indent=2))
        return
    if not res:
        print("No matches found.")
        return
    use_links = links and getattr(sys.stdout, "isatty", lambda: False)()
    top = res[0]["score"]
    for r in res:
        bar = "█" * max(1, round(10 * r["score"] / top)) if top > 0 else ""
        tag = {"speech": "🗣", "screen": "🔤"}.get(r.get("source"), "👁")
        name = os.path.basename(r["video"])
        if use_links:
            name = _osc8("file://" + pathname2url(os.path.abspath(r["video"])), name)
        line = f"{r['time']:>8}  {bar:<10}  {tag}  {name}"
        if r.get("text"):
            snippet = r["text"] if len(r["text"]) <= 70 else r["text"][:67] + "..."
            line += f'  "{snippet}"'
        print(line)
    if top < LOW_SCORE:
        print(
            f"No strong match found (best score {top:.3f}). Try rephrasing the query, "
            "re-indexing at higher --fps, or a bigger --model.",
            file=sys.stderr,
        )


def _parse_time(value: str) -> float:
    """Accept seconds ('90.5'), mm:ss ('1:30') or hh:mm:ss ('1:02:05')."""
    parts = value.split(":")
    if len(parts) > 3:
        raise argparse.ArgumentTypeError(f"invalid time '{value}': use seconds, mm:ss or hh:mm:ss")
    try:
        nums = [float(p) for p in parts]
    except ValueError:
        raise argparse.ArgumentTypeError(f"invalid time '{value}': use seconds, mm:ss or hh:mm:ss") from None
    if any(n < 0 for n in nums):
        raise argparse.ArgumentTypeError(f"invalid time '{value}': times cannot be negative")
    h = nums[0] if len(nums) == 3 else 0.0
    m = nums[-2] if len(nums) >= 2 else 0.0
    return h * 3600 + m * 60 + nums[-1]

def _parse_weights(raw: str | None) -> dict | None:
    if not raw:
        return None
    weights = {}
    for part in raw.split(","):
        if "=" not in part:
            raise SystemExit(f"Invalid --weights '{part}': expected key=value (e.g. visual=1,speech=1,text=1)")
        k, v = part.split("=", 1)
        k = k.strip()
        if k not in ("visual", "speech", "text"):
            raise SystemExit(f"Unknown weight key '{k}': use visual, speech or text")
        try:
            val = float(v.strip())
        except ValueError:
            raise SystemExit(f"Weight for '{k}' must be a number, got '{v.strip()}'") from None
        if val < 0:
            raise SystemExit(f"Weight for '{k}' must be >= 0, got {val:g}")
        weights[k] = val
        return weights 


def _export(res, out_dir):
    """Write a clip around each hit when --export is set (messages go to stderr so --json stays clean)."""
    if not out_dir:
        return
    for path in export_clips(res, out_dir):
        print(f"exported {path}", file=sys.stderr)


def _index_metas(index):
    """Frame metadata for any backend: a plain list on numpy/faiss, fetched on demand for chroma."""
    metas = getattr(index, "metas", None)
    if metas is not None:
        return metas
    collection = getattr(index, "_collection", None)
    if collection is not None:
        return collection.get(include=["metadatas"]).get("metadatas") or []
    return []


def _disk_usage(path: str) -> int:
    total = 0
    for root, _, files in os.walk(path):
        for f in files:
            try:
                total += os.path.getsize(os.path.join(root, f))
            except OSError:
                pass
    return total


def _human_bytes(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if n < 1024 or unit == "TB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024.0


def _show_info(db: str):
    """Print a one-screen summary of what a saved index contains."""
    vs = VidSearch.load(db, load_encoder=False)  # metadata only: no model download, runs instantly
    metas = _index_metas(vs.index)
    by_video = {}
    for m in metas:
        v = by_video.setdefault(m["video"], {"frames": 0, "t_min": m["t"], "t_max": m["t"]})
        v["frames"] += 1
        v["t_min"] = min(v["t_min"], m["t"])
        v["t_max"] = max(v["t_max"], m["t"])
    enc_kw = ", ".join(f"{k}={v}" for k, v in vs.encoder_kw.items())
    print(f"index           {os.path.abspath(db)}")
    print(f"encoder         {vs.encoder_name}" + (f" ({enc_kw})" if enc_kw else ""))
    print(f"index backend   {vs.index_name}")
    print(f"extractor       {vs.extractor_name} @ {vs.fps:g} fps")
    print(f"frames          {len(metas)}")
    print(f"videos          {len(by_video)}")
    print(f"speech          {len(vs.transcript)} segments")
    print(f"on-screen text  {len(vs.screen_text)} segments")
    print(f"size on disk    {_human_bytes(_disk_usage(db))}")
    for v, s in sorted(by_video.items()):
        print(f"  {os.path.basename(v):<40} {s['frames']:>6} frames  {fmt_ts(s['t_min'])}-{fmt_ts(s['t_max'])}")


def _write_outputs(res, args):
    """Write --csv/--srt result files when set (messages go to stderr so --json stays clean)."""
    for name, writer in (("csv", write_csv), ("srt", write_srt)):
        path = getattr(args, name, None)
        if path:
            writer(res, path)
            print(f"saved {path}", file=sys.stderr)


def main(argv=None):
    _use_utf8_output()
    p = argparse.ArgumentParser(prog="vidsearch", description="Search inside videos with natural language.")
    sub = p.add_subparsers(dest="cmd", required=True)

    i = sub.add_parser("index", help="Index a video file or folder")
    i.add_argument("path")
    i.add_argument("-o", "--out", default=".vidsearch")
    i.add_argument("--encoder", default="siglip").completer = _offer(ENCODERS)
    device = i.add_argument("--device", help="device for the encoder: cpu | cuda | mps (default: auto-detect)")
    device.completer = _offer(["cpu", "cuda", "mps"])
    i.add_argument("--index", default="numpy", help="numpy | faiss | chroma").completer = _offer(INDEXES)
    i.add_argument("--model", help="open_clip model name, e.g. ViT-SO400M-14-SigLIP-384 (more accurate, bigger)")
    i.add_argument("--pretrained", help="open_clip pretrained tag, e.g. webli")
    extractor = i.add_argument("--extractor", default="fixed_fps", help="fixed_fps | pyav | keyframes")
    extractor.completer = _offer(EXTRACTORS)
    i.add_argument("--workers", type=int, default=1, metavar="N",
                   help="decode several videos in parallel (default: 1 = serial)")
    i.add_argument("--fps", type=float, default=1.0)
    i.add_argument("--transcribe", action="store_true", help="also index speech with Whisper (needs vidsearch[speech])")
    whisper = i.add_argument("--whisper-model", default="base", help="tiny | base | small | medium | large-v3")
    whisper.completer = _offer(["tiny", "base", "small", "medium", "large-v3"])
    i.add_argument("--language", help="force speech language, e.g. en, bn (default: auto-detect)")
    i.add_argument("--ocr", action="store_true", help="also index on-screen text with EasyOCR (needs vidsearch[ocr])")
    i.add_argument("--ocr-langs", default="en", help="comma-separated EasyOCR languages, e.g. en,bn")
    i.add_argument("--ocr-every", type=float, default=2.0, help="seconds between OCR'd frames")
    i.add_argument("--incremental", action="store_true",
                   help="if an index already exists in --out, load it and skip videos that are "
                        "already indexed and unchanged (new/changed files are appended)")
    i.add_argument("--resume", action="store_true",
                   help="continue an interrupted run: like --incremental, plus the index is "
                        "written back to --out after every video so a killed run only loses "
                        "the file that was being processed")
    i.add_argument("--cache-dir", help="where model downloads are stored (default: VIDSEARCH_CACHE or library cache)")

    s = sub.add_parser("search", help="Search an existing index")
    s.add_argument("query", nargs="?")
    s.add_argument("--image", help="image file to search with instead of a text query")
    s.add_argument("--db", default=".vidsearch")
    s.add_argument("-k", type=int, default=5)
    s.add_argument("--json", action="store_true")
    s.add_argument("--html", help="write an HTML report with thumbnails to this path")
    s.add_argument("--mode", default="auto", choices=["auto", "visual", "speech", "text", "hybrid"])
    s.add_argument("--sort", default="score", choices=["score", "time"],
                   help="sort results by score (default) or time (chronological)")
    s.add_argument("--video", dest="videos", action="append", metavar="NAME_OR_GLOB",
                   help="restrict results to matching videos, e.g. --video lecture1.mp4 or --video 'lecture*' (repeat)")
    s.add_argument("--window", type=float, default=3.0, metavar="SECONDS",
                   help="merge hits from the same video within SECONDS (default: 3)")
    s.add_argument("--from", dest="t_from", type=_parse_time, metavar="TIME",
                   help="only show hits at/after TIME, e.g. 90 or 1:30")
    s.add_argument("--to", dest="t_to", type=_parse_time, metavar="TIME",
                   help="only show hits at/before TIME, e.g. 300 or 5:00")
    s.add_argument("--export", metavar="DIR", help="cut a +/-3s clip around each hit into DIR (needs ffmpeg)")
    s.add_argument("--no-links", action="store_true",
                   help="do not print clickable file links in terminal output")
    s.add_argument("--csv", metavar="PATH", help="also write the results as CSV to this path")
    s.add_argument("--srt", metavar="PATH", help="also write the results as SRT chapter entries to this path")
    s.add_argument("--cache-dir", help="where model downloads are stored (default: VIDSEARCH_CACHE or library cache)")
    s.add_argument("--weights", metavar="WEIGHTS",
                   help="hybrid weights as key=val, e.g. visual=1,speech=1,text=1")

    n = sub.add_parser("info", help="Show what an existing index contains")
    n.add_argument("--db", default=".vidsearch")

    sub.add_parser("doctor", help="Check your setup: Python, torch, CUDA/MPS, ffmpeg, extras, model cache")

    _enable_completion(p)
    a = p.parse_args(argv)
    if getattr(a, "cache_dir", None):
        os.environ["VIDSEARCH_CACHE"] = a.cache_dir
    if a.cmd == "index":
        kw = {k: v for k, v in {"model": a.model, "pretrained": a.pretrained, "device": a.device}.items() if v}
        tkw = {k: v for k, v in {"model": a.whisper_model, "language": a.language}.items() if v}
        if a.workers < 1:
            raise SystemExit(f"--workers must be >= 1, got {a.workers}")
        existing = os.path.join(a.out, "config.json")
        incremental = a.incremental or a.resume
        if incremental and os.path.exists(existing):
            # Resume from the saved index so old vectors/transcripts/manifest survive:
            # the saved encoder/extractor/fps settings are reused unchanged.
            vs = VidSearch.load(a.out)
            if a.transcribe:
                vs.transcriber = get(TRANSCRIBERS, "whisper", **tkw)
            if a.ocr:
                vs.ocr = get(OCRS, "easyocr", **{"languages": a.ocr_langs.split(",")})
                vs.ocr_every = a.ocr_every
        else:
            vs = VidSearch(
                encoder=a.encoder,
                index=a.index,
                fps=a.fps,
                extractor=a.extractor,
                encoder_kw=kw,
                transcriber="whisper" if a.transcribe else None,
                transcriber_kw=tkw,
                ocr="easyocr" if a.ocr else None,
                ocr_kw={"languages": a.ocr_langs.split(",")},
                ocr_every=a.ocr_every,
            )
        vs.add_path(a.path, workers=a.workers, incremental=incremental, save_to=a.out if a.resume else None)
        vs.save(a.out)
        print(f"saved index to {a.out}")
    elif a.cmd == "info":
        _show_info(a.db)
    elif a.cmd == "doctor":
        print(doctor.render(doctor.collect()))
    else:
        if a.image and a.query:
            raise SystemExit("Give either a text query or --image, not both.")
        if a.image and not os.path.isfile(a.image):
            raise SystemExit(f"File not found: {a.image}")
        if a.window < 0:
            raise SystemExit(f"--window must be >= 0 (hits merge within this many seconds), got {a.window:g}")
        if a.t_from is not None and a.t_to is not None and a.t_from > a.t_to:
            raise SystemExit(
                f"--from ({a.t_from:g}s) is after --to ({a.t_to:g}s): the range can never match. "
                "Did you mean to swap them?"
            )
        if a.export:
            ensure_ffmpeg()
        vs = VidSearch.load(a.db)
        if a.image:
            res = vs.search_image(a.image, a.k, videos=a.videos, window=a.window, t_min=a.t_from, t_max=a.t_to,
                                  sort=a.sort)
            _print_results(res, a.json, links=not a.no_links)
            _export(res, a.export)
            _write_outputs(res, a)
            if a.html:
                write_html_report(res, a.html, query=os.path.basename(a.image))
                if not a.json:
                    print(f"saved HTML report to {a.html}")
            return
        weights = _parse_weights(a.weights)
        queries = [a.query] if a.query else iter(lambda: input("query> ").strip(), "")
        for q in queries:
            res = vs.search(q, a.k, mode=a.mode, videos=a.videos, window=a.window, t_min=a.t_from, t_max=a.t_to,
                            sort=a.sort, weights=weights)
            _print_results(res, a.json, links=not a.no_links)
            _export(res, a.export)
            _write_outputs(res, a)
            if a.html:
                write_html_report(res, a.html, query=q)
                if not a.json:
                    print(f"saved HTML report to {a.html}")


if __name__ == "__main__":
    main()
