# PYTHON_ARGCOMPLETE_OK
import argparse
import contextlib
import io
import json
import os
import sys
from urllib.request import pathname2url

os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
os.environ.setdefault("HF_HUB_VERBOSITY", "error")

from . import doctor
from .cli_flags import _doctor, _shared, register_all
from .core import VidSearch, fmt_ts
from .export import ensure_ffmpeg, export_clips, write_csv, write_srt
from .registry import OCRS, TRANSCRIBERS, get
from .report import write_html_report

# Kept importable from this module: tests and third-party code use vidsearch.cli._parse_time / _offer.
_offer = _shared.offer
_parse_time = _shared.parse_time


def _use_utf8_output() -> None:
    """Switch stdout/stderr to UTF-8 so result bars, icons and non-Latin text never crash.

    On Windows, redirected or piped output defaults to the ANSI codepage (e.g. cp1252), which cannot encode them.
    """
    for stream in (sys.stdout, sys.stderr):
        encoding = (getattr(stream, "encoding", None) or "").lower().replace("-", "").replace("_", "")
        if encoding != "utf8" and hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")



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
            video = r["video"]
            if video.startswith(("http://", "https://")):  # remote videos link to their source URL
                name = _osc8(video, name)
            else:
                name = _osc8("file://" + pathname2url(os.path.abspath(video)), name)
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


def _flush_stream(stream) -> None:
    """Best-effort flush that never blocks stdout restoration."""
    if stream is None or getattr(stream, "closed", False):
        return
    flush = getattr(stream, "flush", None)
    if flush is not None:
        try:
            flush()
        except Exception:
            pass


@contextlib.contextmanager
def _quiet_stdout():
    """Keep probe output off stdout (Python-level and fd 1) without temp files."""
    orig_stdout = sys.stdout
    _flush_stream(orig_stdout)
    if sys.__stdout__ is not orig_stdout:
        _flush_stream(sys.__stdout__)

    saved_fd = None
    devnull_fd = None
    try:
        saved_fd = os.dup(1)
        devnull_fd = os.open(os.devnull, os.O_WRONLY)
        os.dup2(devnull_fd, 1)
    except (OSError, ValueError):
        if saved_fd is not None:
            try:
                os.close(saved_fd)
            except OSError:
                pass
            saved_fd = None
        if devnull_fd is not None and devnull_fd != 1:
            try:
                os.close(devnull_fd)
            except OSError:
                pass
        devnull_fd = None
    else:
        if devnull_fd != 1:
            try:
                os.close(devnull_fd)
            except OSError:
                pass
            devnull_fd = None

    quiet = None
    quiet_buffer = None
    try:
        quiet_buffer = io.BytesIO()
        quiet = io.TextIOWrapper(quiet_buffer, encoding="utf-8", errors="replace", write_through=True)
        sys.stdout = quiet
    except Exception:
        if quiet is not None:
            try:
                quiet.close()
            except Exception:
                pass
        if quiet_buffer is not None:
            try:
                quiet_buffer.close()
            except Exception:
                pass
        quiet = None
        quiet_buffer = None

    try:
        yield
    finally:
        try:
            current_stdout = sys.stdout
            seen = set()
            for stream in (orig_stdout, sys.__stdout__, current_stdout):
                if stream is None or stream is quiet or id(stream) in seen:
                    continue
                seen.add(id(stream))
                _flush_stream(stream)
        finally:
            try:
                sys.stdout = orig_stdout
            finally:
                if saved_fd is not None:
                    try:
                        os.dup2(saved_fd, 1)
                    except OSError:
                        pass
                    finally:
                        try:
                            os.close(saved_fd)
                        except OSError:
                            pass
                if quiet is not None:
                    try:
                        quiet.close()
                    except Exception:
                        pass
                if quiet_buffer is not None:
                    try:
                        quiet_buffer.close()
                    except Exception:
                        pass


def main(argv=None):
    _use_utf8_output()
    p = argparse.ArgumentParser(prog="vidsearch", description="Search inside videos with natural language.")
    sub = p.add_subparsers(dest="cmd", required=True)

    i = sub.add_parser("index", help="Index a video file or folder")
    s = sub.add_parser("search", help="Search an existing index")
    register_all(i, s)

    n = sub.add_parser("info", help="Show what an existing index contains")
    n.add_argument("--db", default=".vidsearch")

    d = sub.add_parser("doctor", help="Check your setup: Python, torch, CUDA/MPS, ffmpeg, extras, model cache")
    _doctor.register(d)

    _enable_completion(p)
    a = p.parse_args(argv)
    if getattr(a, "cache_dir", None):
        os.environ["VIDSEARCH_CACHE"] = a.cache_dir
    if a.cmd == "index":
        kw = {k: v for k, v in {"model": a.model, "pretrained": a.pretrained, "device": a.device}.items() if v}
        tkw = {k: v for k, v in {"model": a.whisper_model, "language": a.language}.items() if v}
        if a.workers < 1:
            raise SystemExit(f"--workers must be >= 1, got {a.workers}")
        if a.max_download_mb < 0:
            raise SystemExit(f"--max-download-mb must be >= 0 (0 disables the cap), got {a.max_download_mb}")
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
        vs.add_path(a.path, workers=a.workers, incremental=incremental, save_to=a.out if a.resume else None,
                    max_download_mb=a.max_download_mb)
        vs.save(a.out)
        print(f"saved index to {a.out}")
    elif a.cmd == "info":
        _show_info(a.db)
    elif a.cmd == "doctor":
        if a.json:
            with _quiet_stdout():
                info = doctor.collect()
            print(json.dumps(doctor.json_info(info), indent=2))
        else:
            print(doctor.render(doctor.collect()))
    else:
        if a.image and a.query:
            raise SystemExit("Give either a text query or --image, not both.")
        if a.image and not os.path.isfile(a.image):
            raise SystemExit(f"File not found: {a.image}")
        options = {"videos": a.videos, "window": a.window, "t_min": a.t_from, "t_max": a.t_to, "sort": a.sort}
        if a.top_per_video is not None:
            if a.top_per_video < 1:
                raise SystemExit("--top-per-video must be at least 1")
            options["top_per_video"] = a.top_per_video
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
            res = vs.search_image(a.image, a.k, **options)
            _print_results(res, a.json, links=not a.no_links)
            _export(res, a.export)
            _write_outputs(res, a)
            if a.html:
                write_html_report(res, a.html, query=os.path.basename(a.image))
                if not a.json:
                    print(f"saved HTML report to {a.html}")
            return
        queries = [a.query] if a.query else iter(lambda: input("query> ").strip(), "")
        for q in queries:
            res = vs.search(q, a.k, mode=a.mode, **options)
            _print_results(res, a.json, links=not a.no_links)
            _export(res, a.export)
            _write_outputs(res, a)
            if a.html:
                write_html_report(res, a.html, query=q)
                if not a.json:
                    print(f"saved HTML report to {a.html}")


if __name__ == "__main__":
    main()
