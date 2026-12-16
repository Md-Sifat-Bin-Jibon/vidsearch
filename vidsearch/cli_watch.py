"""keep an index up to date with a folder (issue #90).

. The index flags
(--encoder, --extractor, --fps, ...) come from the same cli_flags modules that
`vidsearch index` uses, so both commands always offer the same options.
"""
import argparse
import os
import sys

from .cli_flags import cache, extraction, model, ocr, speech
from .cli_flags._config import apply_defaults
from .core import VidSearch
from .registry import OCRS, TRANSCRIBERS, get
from .watch import require_watchdog, watch


def add_parser(sub) -> argparse.ArgumentParser:
    """Add `watch` to the CLI's subparsers and return its parser."""
    w = sub.add_parser("watch", help="Watch a folder and index new videos as they arrive")
    w.add_argument("folder")
    w.add_argument("--db", default=".vidsearch", help="index folder to load, or to create if it has no index yet")
    w.add_argument("--settle", type=float, default=2.0, metavar="SECONDS",
                   help="a file must keep the same size this long before it is indexed (default: 2)")
    unused = argparse.ArgumentParser(add_help=False)  # these modules also take the search parser
    for mod in (model, extraction, speech, ocr, cache):
        mod.register(w, unused)
    return w


def _fill_index_defaults(args, index, search) -> None:
    """Fill --encoder/--fps from the [index] section of the config file or VIDSEARCH_INDEX_* env vars."""
    as_index = argparse.Namespace(cmd="index")
    apply_defaults(as_index, index=index, search=search)
    for key, value in vars(as_index).items():
        if key != "cmd" and not hasattr(args, key):
            setattr(args, key, value)


def run(args, index, search) -> None:
    """Run `vidsearch watch`. `index` and `search` are the CLI's parsers, used for config defaults."""
    if args.settle <= 0:
        raise SystemExit(f"--settle must be > 0, got {args.settle:g}")
    if args.workers < 1:
        raise SystemExit(f"--workers must be >= 1, got {args.workers}")
    if not os.path.isdir(args.folder):
        raise SystemExit(f"not a folder: {args.folder}")
    require_watchdog()  # fail before the model is loaded, which can take a while
    _fill_index_defaults(args, index, search)

    tkw = {k: v for k, v in {"model": args.whisper_model, "language": args.language}.items() if v}
    ocr_kw = {"languages": args.ocr_langs.split(",")}
    if os.path.exists(os.path.join(args.db, "config.json")):
        print(f"using the index in {args.db} (its saved encoder, extractor and fps)", file=sys.stderr)
        vs = VidSearch.load(args.db)
        # load() never restores speech or OCR, so attach them again when asked, like `index --incremental`
        if args.transcribe:
            vs.transcriber = get(TRANSCRIBERS, "whisper", **tkw)
        if args.ocr:
            vs.ocr = get(OCRS, "easyocr", **ocr_kw)
            vs.ocr_every = args.ocr_every
    else:
        kw = {k: v for k, v in {"model": args.model,
                                "pretrained": args.pretrained,
                                "device": args.device}.items()
              if v}
        vs = VidSearch(encoder=args.encoder,
                       index=args.index,
                       fps=args.fps,
                       extractor=args.extractor,
                       encoder_kw=kw,
                       transcriber="whisper" if args.transcribe else None,
                       transcriber_kw=tkw,
                       ocr="easyocr" if args.ocr else None,
                       ocr_kw=ocr_kw,
                       ocr_every=args.ocr_every)

    watch(vs, args.folder, args.db, settle=args.settle, workers=args.workers)
