import argparse
import json
import os
import sys

os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
os.environ.setdefault("HF_HUB_VERBOSITY", "error")

from .core import VidSearch
from .export import ensure_ffmpeg, export_clips
from .report import write_html_report


def _use_utf8_output() -> None:
    """Switch stdout/stderr to UTF-8 so result bars, icons and non-Latin text never crash.

    On Windows, redirected or piped output defaults to the ANSI codepage (e.g. cp1252), which cannot encode them.
    """
    for stream in (sys.stdout, sys.stderr):
        encoding = (getattr(stream, "encoding", None) or "").lower().replace("-", "").replace("_", "")
        if encoding != "utf8" and hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")


def _print_results(res, as_json: bool):
    if as_json:
        print(json.dumps(res, indent=2))
        return
    if not res:
        print("No matches found.")
        return
    top = res[0]["score"]
    for r in res:
        bar = "█" * max(1, round(10 * r["score"] / top)) if top > 0 else ""
        tag = {"speech": "🗣", "screen": "🔤"}.get(r.get("source"), "👁")
        line = f"{r['time']:>8}  {bar:<10}  {tag}  {os.path.basename(r['video'])}"
        if r.get("text"):
            snippet = r["text"] if len(r["text"]) <= 70 else r["text"][:67] + "..."
            line += f'  "{snippet}"'
        print(line)


def _seconds(value: str) -> float:
    """Parse a --window value: a number of seconds, 0 or more."""
    try:
        seconds = float(value)
    except ValueError:
        seconds = -1.0
    if not 0 <= seconds < float("inf"):
        raise argparse.ArgumentTypeError(f"expected a number of seconds, 0 or more, got '{value}'")
    return seconds


def _export(res, out_dir):
    """Write a clip around each hit when --export is set (messages go to stderr so --json stays clean)."""
    if not out_dir:
        return
    for path in export_clips(res, out_dir):
        print(f"exported {path}", file=sys.stderr)


def main(argv=None):
    _use_utf8_output()
    p = argparse.ArgumentParser(prog="vidsearch", description="Search inside videos with natural language.")
    sub = p.add_subparsers(dest="cmd", required=True)

    i = sub.add_parser("index", help="Index a video file or folder")
    i.add_argument("path")
    i.add_argument("-o", "--out", default=".vidsearch")
    i.add_argument("--encoder", default="siglip")
    i.add_argument("--index", default="numpy", help="numpy | faiss | chroma")
    i.add_argument("--model", help="open_clip model name, e.g. ViT-SO400M-14-SigLIP-384 (more accurate, bigger)")
    i.add_argument("--pretrained", help="open_clip pretrained tag, e.g. webli")
    i.add_argument("--extractor", default="fixed_fps", help="fixed_fps | pyav")
    i.add_argument("--fps", type=float, default=1.0)
    i.add_argument("--transcribe", action="store_true", help="also index speech with Whisper (needs vidsearch[speech])")
    i.add_argument("--whisper-model", default="base", help="tiny | base | small | medium | large-v3")
    i.add_argument("--language", help="force speech language, e.g. en, bn (default: auto-detect)")
    i.add_argument("--ocr", action="store_true", help="also index on-screen text with EasyOCR (needs vidsearch[ocr])")
    i.add_argument("--ocr-langs", default="en", help="comma-separated EasyOCR languages, e.g. en,bn")
    i.add_argument("--ocr-every", type=float, default=2.0, help="seconds between OCR'd frames")

    s = sub.add_parser("search", help="Search an existing index")
    s.add_argument("query", nargs="?")
    s.add_argument("--image", help="image file to search with instead of a text query")
    s.add_argument("--db", default=".vidsearch")
    s.add_argument("-k", type=int, default=5)
    s.add_argument("--json", action="store_true")
    s.add_argument("--html", help="write an HTML report with thumbnails to this path")
    s.add_argument("--mode", default="auto", choices=["auto", "visual", "speech", "text", "hybrid"])
    s.add_argument("--video", dest="videos", action="append", metavar="NAME_OR_GLOB",
                   help="restrict results to matching videos, e.g. --video lecture1.mp4 or --video 'lecture*' (repeat)")
    s.add_argument("--window", type=_seconds, default=3.0, metavar="SECONDS",
                   help="merge hits from the same video within this many seconds (default: 3, 0 keeps them all)")
    s.add_argument("--export", metavar="DIR", help="cut a +/-3s clip around each hit into DIR (needs ffmpeg)")

    a = p.parse_args(argv)
    if a.cmd == "index":
        kw = {k: v for k, v in {"model": a.model, "pretrained": a.pretrained}.items() if v}
        tkw = {k: v for k, v in {"model": a.whisper_model, "language": a.language}.items() if v}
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
        vs.add_path(a.path)
        vs.save(a.out)
        print(f"saved index to {a.out}")
    else:
        if a.image and a.query:
            raise SystemExit("Give either a text query or --image, not both.")
        if a.image and not os.path.isfile(a.image):
            raise SystemExit(f"File not found: {a.image}")
        if a.export:
            ensure_ffmpeg()
        vs = VidSearch.load(a.db)
        if a.image:
            res = vs.search_image(a.image, a.k, videos=a.videos, window=a.window)
            _print_results(res, a.json)
            _export(res, a.export)
            if a.html:
                write_html_report(res, a.html, query=os.path.basename(a.image))
                if not a.json:
                    print(f"saved HTML report to {a.html}")
            return
        queries = [a.query] if a.query else iter(lambda: input("query> ").strip(), "")
        for q in queries:
            res = vs.search(q, a.k, mode=a.mode, videos=a.videos, window=a.window)
            _print_results(res, a.json)
            _export(res, a.export)
            if a.html:
                write_html_report(res, a.html, query=q)
                if not a.json:
                    print(f"saved HTML report to {a.html}")


if __name__ == "__main__":
    main()
