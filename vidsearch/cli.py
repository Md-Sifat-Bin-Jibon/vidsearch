import argparse
import json
import os

os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
os.environ.setdefault("HF_HUB_VERBOSITY", "error")

from .core import VidSearch


def _print_results(res, as_json: bool, min_score: float = 0.0):
    kept = [r for r in res if r["score"] >= min_score]
    if as_json:
        print(json.dumps(kept, indent=2))
        return
    if not kept:
        print("No good match found." if res else "No matches found.")
        return
    top = kept[0]["score"]
    for r in kept:
        bar = "█" * max(1, round(10 * r["score"] / top)) if top > 0 else ""
        tag = {"speech": "🗣", "screen": "🔤"}.get(r.get("source"), "👁")
        line = f"{r['time']:>8}  {bar:<10}  {tag}  {os.path.basename(r['video'])}"
        if r.get("text"):
            snippet = r["text"] if len(r["text"]) <= 70 else r["text"][:67] + "..."
            line += f'  "{snippet}"'
        print(line)


def main(argv=None):
    p = argparse.ArgumentParser(prog="vidsearch", description="Search inside videos with natural language.")
    sub = p.add_subparsers(dest="cmd", required=True)

    i = sub.add_parser("index", help="Index a video file or folder")
    i.add_argument("path")
    i.add_argument("-o", "--out", default=".vidsearch")
    i.add_argument("--encoder", default="siglip")
    i.add_argument("--index", default="numpy", help="numpy | faiss")
    i.add_argument("--model", help="open_clip model name, e.g. ViT-SO400M-14-SigLIP-384 (more accurate, bigger)")
    i.add_argument("--pretrained", help="open_clip pretrained tag, e.g. webli")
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
    s.add_argument(
        "--min-score", type=float, default=0.1, help="hide hits scoring below this (0 shows everything; default 0.1)"
    )
    s.add_argument("--mode", default="auto", choices=["auto", "visual", "speech", "text", "hybrid"])

    a = p.parse_args(argv)
    if a.cmd == "index":
        kw = {k: v for k, v in {"model": a.model, "pretrained": a.pretrained}.items() if v}
        tkw = {k: v for k, v in {"model": a.whisper_model, "language": a.language}.items() if v}
        vs = VidSearch(
            encoder=a.encoder,
            index=a.index,
            fps=a.fps,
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
        vs = VidSearch.load(a.db)
        if a.image:
            _print_results(vs.search_image(a.image, a.k), a.json, a.min_score)
            return
        queries = [a.query] if a.query else iter(lambda: input("query> ").strip(), "")
        for q in queries:
            _print_results(vs.search(q, a.k, mode=a.mode), a.json, a.min_score)


if __name__ == "__main__":
    main()
