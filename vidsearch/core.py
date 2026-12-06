import fnmatch
import json
import os
import sys
from collections import Counter
from typing import List, Optional

try:
    from tqdm import tqdm
except ImportError:  # the progress bar is optional; indexing still works without it
    tqdm = None

from . import encoders, extractors, indexes, transcribers  # noqa: F401  (registers plugins)
from . import ocr as _ocr_plugins  # noqa: F401
from .registry import ENCODERS, EXTRACTORS, INDEXES, OCRS, TRANSCRIBERS, get
from .transcript import TranscriptIndex, tokenize

VIDEO_EXT = {".avi", ".flv", ".m4v", ".mkv", ".mov", ".mp4", ".mpeg", ".mpg", ".ts", ".webm", ".wmv"}


def match_video(path: str, patterns: List[str]) -> bool:
    """True if any pattern matches the video's basename (case-insensitive) or its full path (glob)."""
    base = os.path.basename(path).lower()
    return any(fnmatch.fnmatch(base, p.lower()) or fnmatch.fnmatch(path, p) for p in patterns)


def fmt_ts(sec: float) -> str:
    h, rem = divmod(int(sec), 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


def merge_hits(hits, window: float = 3.0):
    """Collapse hits from the same video within `window` seconds; keep best score."""
    if window < 0:
        raise ValueError(f"window must be >= 0, got {window}")
    out = []
    for score, meta in sorted(hits, key=lambda h: -h[0]):
        if any(o["video"] == meta["video"] and abs(o["t"] - meta["t"]) <= window for _, o in out):
            continue
        out.append((score, meta))
    return out


class VidSearch:
    def __init__(
        self,
        encoder="siglip",
        index="numpy",
        extractor="fixed_fps",
        fps=1.0,
        batch_size=32,
        encoder_kw=None,
        transcriber=None,
        transcriber_kw=None,
        ocr=None,
        ocr_kw=None,
        ocr_every: float = 2.0,
    ):
        self.encoder_name, self.index_name = encoder, index
        self.extractor_name, self.fps = extractor, fps
        self.encoder_kw = encoder_kw or {}
        self.encoder = get(ENCODERS, encoder, **self.encoder_kw)
        self.extractor = get(EXTRACTORS, extractor, fps=fps)
        self.index = get(INDEXES, index)
        self.batch_size = batch_size
        self.transcriber = get(TRANSCRIBERS, transcriber, **(transcriber_kw or {})) if transcriber else None
        self.transcript = TranscriptIndex()
        self.ocr = get(OCRS, ocr, **(ocr_kw or {})) if ocr else None
        self.ocr_every = ocr_every
        self.screen_text = TranscriptIndex(source="screen", file="screen_text.json")

    # ---- indexing ----
    def add_video(self, path: str, verbose=True) -> int:
        buf, metas, n = [], [], 0
        last_ocr_t, last_text = None, None
        frames = self.extractor.frames(path)
        if verbose and tqdm is not None:
            # disable=None hides the bar when stderr is not a TTY (pipes, CI, --json)
            frames = tqdm(frames, desc=os.path.basename(path), unit="frame", disable=None)
        for t, img in frames:
            if self.ocr is not None and (last_ocr_t is None or t - last_ocr_t >= self.ocr_every):
                last_ocr_t = t
                text = self.ocr.read(img)
                if text and text != last_text:  # skip the same caption repeated across frames
                    self.screen_text.add(os.path.abspath(path), t, t + self.ocr_every, text)
                last_text = text
            buf.append(img)
            metas.append({"video": os.path.abspath(path), "t": t})
            if len(buf) >= self.batch_size:
                self.index.add(self.encoder.encode_images(buf), metas)
                n += len(buf)
                buf, metas = [], []
        if buf:
            self.index.add(self.encoder.encode_images(buf), metas)
            n += len(buf)
        if self.ocr is not None:
            wm = self._drop_watermark_words(os.path.abspath(path))
            if verbose and wm["words"]:
                print(
                    f"dropped {wm['words']} watermark word(s) and {wm['segments']} "
                    f"now-empty text segment(s) from {path}"
                )
        if self.transcriber is not None:
            n_seg = 0
            for start, end, text in self.transcriber.segments(path):
                self.transcript.add(os.path.abspath(path), start, end, text)
                n_seg += 1
            if verbose:
                print(f"transcribed {n_seg} speech segments from {path}")
        if verbose:
            print(f"indexed {n} frames from {path}")
        return n

    @staticmethod
    def _index_count(index) -> Optional[int]:
        """Best-effort vector count for any backend; None when it cannot be determined."""
        metas = getattr(index, "metas", None)
        if metas is not None:
            return len(metas)
        collection = getattr(index, "_collection", None)  # chroma backend
        if collection is not None:
            try:
                return collection.count()
            except Exception:
                return None
        return None

    def _drop_watermark_words(self, video: str, share: float = 0.6, min_segments: int = 3) -> dict:
        """Remove watermark words from this video's on-screen text (issue #29).

        A channel handle or series title burned into almost every frame matches
        many queries and drowns real hits. Any word appearing in more than
        `share` of the video's OCR'd segments is removed from them; segments
        left with no text at all are dropped. Needs at least `min_segments`
        segments so a single static caption can never qualify as a watermark.
        """
        segs = [s for s in self.screen_text.segments if s["video"] == video]
        if len(segs) < min_segments:
            return {"words": 0, "segments": 0}
        counts: Counter = Counter()
        for s in segs:
            counts.update(set(tokenize(s["text"])))
        watermark = {w for w, c in counts.items() if c / len(segs) > share}
        if not watermark:
            return {"words": 0, "segments": 0}
        words_removed = 0
        for s in segs:
            words = s["text"].split()
            kept = [w for w in words if not (set(tokenize(w)) & watermark)]
            words_removed += len(words) - len(kept)
            s["text"] = " ".join(kept)  # may become empty -> dropped below
        before = sum(1 for s in self.screen_text.segments if s["video"] == video)
        self.screen_text.segments = [
            s for s in self.screen_text.segments
            if s["video"] != video or s["text"].strip()
        ]
        after = sum(1 for s in self.screen_text.segments if s["video"] == video)
        return {"words": words_removed, "segments": before - after}

    def add_path(self, path: str) -> int:
        """Index a video file or a folder of videos.

        When indexing a folder, a file that cannot be fully indexed is reported on
        stderr instead of aborting the whole run, so one broken download can no
        longer discard the work already done on the other files. Frames decoded
        before the failure stay in the index (they are valid data); the warning
        says exactly how many were kept when the backend can count them.
        """
        if os.path.isdir(path):
            total, failed = 0, []
            for root, _, files in os.walk(path):
                for f in sorted(files):
                    if os.path.splitext(f)[1].lower() in VIDEO_EXT:
                        fp = os.path.join(root, f)
                        before = self._index_count(getattr(self, "index", None))
                        try:
                            total += self.add_video(fp)
                        except (SystemExit, Exception) as e:
                            failed.append(fp)
                            kept = None
                            if before is not None:
                                after = self._index_count(self.index)
                                if after is not None:
                                    kept = after - before
                            if kept:
                                print(
                                    f"{f}: interrupted after {kept} frame(s) were indexed "
                                    f"(kept in the index): {e}",
                                    file=sys.stderr,
                                )
                            else:
                                print(f"skipped {f}: {e}", file=sys.stderr)
            if failed:
                print(
                    f"{len(failed)} file(s) could not be fully indexed; everything else was saved",
                    file=sys.stderr,
                )
            return total
        return self.add_video(path)

    # ---- search ----
    def _format(self, hits, k: int, window: float = 3.0) -> List[dict]:
        out = []
        for s, m in merge_hits(hits, window)[:k]:
            r = {"score": round(s, 4), "video": m["video"], "t": m["t"], "time": fmt_ts(m["t"])}
            r["source"] = m.get("source", "visual")
            if "text" in m:
                r["text"] = m["text"]
            out.append(r)
        return out

    def search(self, query: str, k: int = 5, mode: str = "auto", videos: Optional[List[str]] = None,
               window: float = 3.0) -> List[dict]:
        """mode: visual, speech, text (on-screen), hybrid, or auto (hybrid if any text index exists).
        videos: optional name/glob patterns; only hits from matching videos are returned.
        window: hits from the same video within `window` seconds are merged (best score kept)."""
        fetch = k * 20 if videos else k * 5
        if mode == "auto":
            mode = "hybrid" if len(self.transcript) or len(self.screen_text) else "visual"
        if mode not in ("visual", "speech", "text", "hybrid"):
            raise ValueError(f"Unknown mode '{mode}'. Use visual, speech, text, hybrid or auto.")
        if mode == "speech" and not len(self.transcript):
            raise SystemExit("This index has no transcript. Re-index with: vidsearch index <path> --transcribe")
        if mode == "text" and not len(self.screen_text):
            raise SystemExit("This index has no on-screen text. Re-index with: vidsearch index <path> --ocr")
        speech = self.transcript.search(query, fetch) if mode in ("speech", "hybrid") else []
        screen = self.screen_text.search(query, fetch) if mode in ("text", "hybrid") else []
        if videos:
            speech = [h for h in speech if match_video(h[1]["video"], videos)]
            screen = [h for h in screen if match_video(h[1]["video"], videos)]
        if mode == "speech":
            return self._format(speech, k, window)
        if mode == "text":
            return self._format(screen, k, window)
        q = self.encoder.encode_text([query])[0]
        visual = self.index.search(q, fetch)
        if videos:
            visual = [h for h in visual if match_video(h[1]["video"], videos)]
        if mode == "visual":
            return self._format(visual, k, window)
        # Hybrid: visual cosine scores are small (~0.0-0.2), so rescale them to at most 0.8.
        # A full keyword match in speech/on-screen text (score 1.0) therefore outranks the best visual frame.
        top = max((s for s, _ in visual), default=0)
        scaled = [(0.8 * s / top if top > 0 else 0.0, m) for s, m in visual]
        return self._format(scaled + speech + screen, k, window)

    def search_image(self, path: str, k: int = 5, videos: Optional[List[str]] = None,
                     window: float = 3.0) -> List[dict]:
        from PIL import Image, UnidentifiedImageError
        # wrap PIL's UnidentifiedImageError in SystemExit so that the CLI can catch it and print a nice message
        try:
            img = Image.open(path).convert("RGB")
        except UnidentifiedImageError:
            raise SystemExit(f"Failed to identify image file: {path}")

        q = self.encoder.encode_images([img])[0]
        hits = self.index.search(q, k * 20 if videos else k * 5)
        if videos:
            hits = [h for h in hits if match_video(h[1]["video"], videos)]
        return self._format(hits, k, window)


    # ---- persistence ----
    def save(self, path: str):
        self.index.save(path)
        if len(self.transcript):
            self.transcript.save(path)
        if len(self.screen_text):
            self.screen_text.save(path)
        with open(os.path.join(path, "config.json"), "w") as f:
            json.dump(
                    {"encoder": self.encoder_name,
                    "index": self.index_name,
                    "encoder_kw": self.encoder_kw,
                    "extractor": self.extractor_name,
                    "fps":  self.fps },
                    f,)

    @classmethod
    def load(cls, path: str, load_encoder: bool = True) -> "VidSearch":
        """Load a saved index from `path`.

        With `load_encoder=False` the image/text encoder is not instantiated, which
        avoids downloading the model for metadata-only commands like `vidsearch info`.
        """
        if not os.path.exists(os.path.join(path, "config.json")):
            raise SystemExit(f"No index found at '{path}'. Run: vidsearch index <video-or-folder> first.")
        with open(os.path.join(path, "config.json")) as f:
            cfg = json.load(f)
        obj = cls.__new__(cls)
        obj.encoder_name, obj.index_name = cfg["encoder"], cfg["index"]
        obj.encoder_kw = cfg.get("encoder_kw", {})
        obj.encoder = get(ENCODERS, cfg["encoder"], **obj.encoder_kw) if load_encoder else None
        obj.index = INDEXES[cfg["index"]].load(path)
        # Older indexes have no "extractor"/"fps" in config.json: fall back to
        # the defaults they were built with.
        obj.extractor_name = cfg.get("extractor",  "fixed_fps")
        obj.fps = cfg.get("fps",1.0)
        obj.extractor = get( EXTRACTORS, obj.extractor_name,  fps=obj.fps)
        obj.batch_size = 32
        obj.ocr_every = 2.0
        obj.transcriber = None
        obj.transcript = TranscriptIndex.load(path)
        obj.ocr = None
        obj.screen_text = TranscriptIndex.load(path, source="screen", file="screen_text.json")
        return obj
