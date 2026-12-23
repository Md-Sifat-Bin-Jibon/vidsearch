# PYTHON_ARGCOMPLETE_OK
import argparse
import contextlib
import io
import json
import logging
import os
import sys
import traceback
from urllib.request import pathname2url

os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
os.environ.setdefault("HF_HUB_VERBOSITY", "error")

from . import cli_watch, doctor, report
from .chapters import video_chapters
from .cli_flags import _doctor, _shared, register_all
from .cli_flags._config import apply_defaults
from .core import VidSearch, fmt_ts
from .export import ensure_ffmpeg, export_clips, write_csv, write_srt
from .logsetup import configure_cli_logging
from .output_format import check_template, format_hit
from .registry import OCRS, TRANSCRIBERS, get
from .remote import is_url
from .report import write_html_report
from .sources import expand_inputs, has_glob

# Kept importable from this module: tests and third-party code use vidsearch.cli._parse_time / _offer.
_offer = _shared.offer
_parse_time = _shared.parse_time

log = logging.getLogger(__name__)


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


# Exit codes of `vidsearch`, so scripts can tell "nothing found" from "something went wrong".
EXIT_OK = 0  # success; for `search`, at least one hit
EXIT_NO_MATCHES = 1  # `search` ran fine but found nothing
EXIT_ERROR = 2  # usage or runtime error (argparse uses 2 for usage errors too)

LOW_SCORE = 0.05  # below this, the best hit is unlikely to be what the user is looking for
JSON_THUMB_SIZE = 160
JSON_THUMB_QUALITY = 75


def _osc8(uri: str, text: str) -> str:
    return f"\x1b]8;;{uri}\x1b\\{text}\x1b]8;;\x1b\\"


def _with_json_thumbs(res):
    out = []
    for r in res:
        thumb = report.extract_thumbnail(
            r["video"],
            r["t"],
            max_width=JSON_THUMB_SIZE,
            max_height=JSON_THUMB_SIZE,
            quality=JSON_THUMB_QUALITY,
        )
        out.append({**r, "thumb": thumb} if thumb else r)
    return out


def _file_link(video: str, text: str) -> str:
    """Wrap ``text`` in a clickable link to ``video``: its URL if remote, else a file:// URI."""
    if video.startswith(("http://", "https://")):  # remote videos link to their source URL
        return _osc8(video, text)
    return _osc8("file://" + pathname2url(os.path.abspath(video)), text)


def _print_results(res, as_json: bool, links: bool = True, color: bool = True,
                   json_thumbs: bool = False, fmt=None):
    if as_json:
        payload = _with_json_thumbs(res) if json_thumbs else res
        print(json.dumps(payload, indent=2))
        return
    use_links = links and getattr(sys.stdout, "isatty", lambda: False)()
    if fmt is not None:  # --format: exactly one line per hit on stdout, nothing else
        if not res:
            print("No matches found.", file=sys.stderr)
        for r in res:
            print(format_hit(r, fmt, link=_file_link if use_links else None))
        _warn_if_weak(res)
        return
    if not res:
        print("No matches found.")
        return
    top = res[0]["score"]
    for r in res:
        bar = ("█" if color else "#") * max(1, round(10 * r["score"] / top)) if top > 0 else ""
        tag = {"speech": "🗣", "screen": "🔤"}.get(r.get("source"), "👁") if color else ""
        name = os.path.basename(r["video"])
        if use_links:
            name = _file_link(r["video"], name)
        line = f"{r['time']:>8}  {bar:<10}"
        if tag:
            line += f"  {tag}"
        line += f"  {name}"
        if r.get("chapter"):
            line += f"  [{r['chapter']}]"
        if r.get("text"):
            snippet = r["text"] if len(r["text"]) <= 70 else r["text"][:67] + "..."
            line += f'  "{snippet}"'
        print(line)
    _warn_if_weak(res)


def _warn_if_weak(res) -> None:
    """Hint on stderr when even the best hit is unlikely to be what the user is looking for."""
    if res and res[0]["score"] < LOW_SCORE:
        print(
            f"No strong match found (best score {res[0]['score']:.3f}). Try rephrasing the query, "
            "re-indexing at higher --fps, or a bigger --model.",
            file=sys.stderr,
        )



def _export(res, out_dir):
    """Write a clip around each hit when --export is set (messages go to stderr so --json stays clean)."""
    if not out_dir:
        return
    for path in export_clips(res, out_dir):
        log.info("exported %s", path)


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
    for v, record in vs.videos.items():
        if v not in by_video and isinstance(record, dict) and record.get("chapters"):
            by_video[v] = {"frames": 0, "t_min": 0, "t_max": 0}
    for v, s in sorted(by_video.items()):
        span = f"  {fmt_ts(s['t_min'])}-{fmt_ts(s['t_max'])}" if s["frames"] else ""
        print(f"  {os.path.basename(v):<40} {s['frames']:>6} frames{span}")
        for start, end, title in video_chapters(vs.videos.get(v, {})):
            print(f"    {fmt_ts(start)}-{fmt_ts(end)}  {title}")


def _write_outputs(res, args):
    """Write --csv/--srt result files when set (messages go to stderr so --json stays clean)."""
    for name, writer in (("csv", write_csv), ("srt", write_srt)):
        path = getattr(args, name, None)
        if path:
            writer(res, path)
            log.info("saved %s", path)


def _page(results, k, offset):
    """Return the requested page of a result list."""
    if offset:
        return results[offset:offset + k]
    return results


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

    i = sub.add_parser("index", help="Index video files, folders or glob patterns")
    s = sub.add_parser("search", help="Search an existing index")
    register_all(i, s)

    n = sub.add_parser("info", help="Show what an existing index contains")
    n.add_argument("--db", default=".vidsearch")

    d = sub.add_parser("doctor", help="Check your setup: Python, torch, CUDA/MPS, ffmpeg, extras, model cache")
    _doctor.register(d)
    cli_watch.add_parser(sub)

    _enable_completion(p)
    a = p.parse_args(argv)
    if a.cmd != "doctor":
        config_path = apply_defaults(a, index=i, search=s)
    configure_cli_logging(quiet=getattr(a, "quiet", False), verbose=getattr(a, "verbose", False))
    if getattr(a, "cache_dir", None):
        os.environ["VIDSEARCH_CACHE"] = a.cache_dir
    if a.cmd == "index":
        kw = {k: v for k, v in {"model": a.model, "pretrained": a.pretrained, "device": a.device}.items() if v}
        tkw = {k: v for k, v in {"model": a.whisper_model, "language": a.language}.items() if v}
        if a.workers < 1:
            raise SystemExit(f"--workers must be >= 1, got {a.workers}")
        if a.max_download_mb < 0:
            raise SystemExit(f"--max-download-mb must be >= 0 (0 disables the cap), got {a.max_download_mb}")
        if not a.path and not a.from_list:
            raise SystemExit("Give a video file, folder, glob pattern or URL to index, or --from-list FILE.")
        # One plain path or URL keeps the original behaviour; several paths, globs or a list are
        # expanded up front, so a typo fails before the model loads.
        one = a.path[0] if len(a.path) == 1 and not a.from_list else None
        single = one is not None and (is_url(one) or os.path.exists(one) or not has_glob(one))
        videos = None if single else expand_inputs(a.path, a.from_list)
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
        save_to = a.out if a.resume else None
        if videos is None:
            vs.add_path(a.path[0], workers=a.workers, incremental=incremental, save_to=save_to,
                        max_download_mb=a.max_download_mb)
        else:
            vs.add_videos(videos, workers=a.workers, incremental=incremental, save_to=save_to,
                          max_download_mb=a.max_download_mb)
        vs.save(a.out)
        log.info("saved index to %s", a.out)
    elif a.cmd == "info":
        _show_info(a.db)
        print(f"config          {config_path or '(none)'}")
    elif a.cmd == "doctor":
        if a.json:
            with _quiet_stdout():
                info = doctor.collect()
            print(json.dumps(doctor.json_info(info), indent=2))
        else:
            print(doctor.render(doctor.collect()))
    elif a.cmd == "watch":
        cli_watch.run(a, index=i, search=s)
    else:
        if a.offset < 0:
            raise SystemExit(f"--offset must be >= 0, got {a.offset}")
        if a.image and a.query:
            raise SystemExit("Give either a text query or --image, not both.")
        if a.format is not None:
            if a.json:
                raise SystemExit("Give either --json or --format, not both.")
            check_template(a.format)  # fail before loading the index or the model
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
        request_k = a.k + a.offset
        vs = VidSearch.load(a.db)
        color = not (a.no_color or os.environ.get("NO_COLOR"))
        if a.image:
            res = _page(vs.search_image(a.image, request_k, **options), a.k, a.offset)
            _print_results(res, a.json, links=not a.no_links, color=color,
                           json_thumbs=a.json_thumbs, fmt=a.format)
            _export(res, a.export)
            _write_outputs(res, a)
            if a.html:
                write_html_report(res, a.html, query=os.path.basename(a.image))
                if not (a.json or a.format):
                    log.info("saved HTML report to %s", a.html)
            return EXIT_OK if res else EXIT_NO_MATCHES
        found = False
        queries = [a.query] if a.query else iter(lambda: input("query> ").strip(), "")
        for q in queries:
            res = _page(vs.search(q, request_k, mode=a.mode, **options), a.k, a.offset)
            found = found or bool(res)
            _print_results(res, a.json, links=not a.no_links, color=color,
                           json_thumbs=a.json_thumbs, fmt=a.format)
            _export(res, a.export)
            _write_outputs(res, a)
            if a.html:
                write_html_report(res, a.html, query=q)
                if not (a.json or a.format):
                    log.info("saved HTML report to %s", a.html)
        if a.query and not found:  # the interactive prompt always ends with EXIT_OK
            return EXIT_NO_MATCHES
    return EXIT_OK


def run(argv=None) -> int:
    """Console entry point: run ``main`` and turn its outcome into an exit code.

    0 = success (for ``search``: hits found), 1 = no matches, 2 = usage or runtime error.
    ``main`` itself still raises ``SystemExit("message")`` on errors, so Python callers are unaffected.
    """
    try:
        return main(argv)
    except SystemExit as e:
        if e.code is None or isinstance(e.code, int):
            raise  # argparse's own exits: --help is 0, a usage error is already 2
        print(e.code, file=sys.stderr)
        return EXIT_ERROR
    except Exception:
        traceback.print_exc()
        return EXIT_ERROR


if __name__ == "__main__":
    sys.exit(run())
    sys.exit(run())
