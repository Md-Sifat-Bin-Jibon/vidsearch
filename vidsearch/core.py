import fnmatch
import json
import logging
import os
from collections import Counter, deque
from functools import cached_property
from queue import Empty
from typing import List, Optional
from urllib.parse import urlparse

from .chapters import read_chapters, video_chapters
from .remote import DEFAULT_MAX_DOWNLOAD_MB, download_to_temp, is_url, remote_size
from .youtube import download_youtube_to_temp, is_youtube_url

try:
    from tqdm import tqdm
except ImportError:  # the progress bar is optional; indexing still works without it
    tqdm = None

from . import diarizers, encoders, extractors, indexes, transcribers  # noqa: F401  (registers plugins)
from . import ocr as _ocr_plugins  # noqa: F401
from .diarizers.base import assign_speaker
from .encoders.base import Encoder
from .logsetup import progress_enabled
from .registry import DIARIZERS, ENCODERS, EXTRACTORS, INDEXES, OCRS, TRANSCRIBERS, get
from .transcript import TranscriptIndex, tokenize

log = logging.getLogger(__name__)

VIDEO_EXT = {".avi", ".flv", ".m4v", ".mkv", ".mov", ".mp4", ".mpeg", ".mpg", ".ts", ".webm", ".wmv"}

# Schema version of the saved index (config.json). Bump when the on-disk format
# changes and add a migration step in load() for every older version.
FORMAT_VERSION = 1


def match_video(path: str, patterns: List[str]) -> bool:
    """True if any pattern matches the video's basename (case-insensitive) or its full path (glob)."""
    base = os.path.basename(path).lower()
    return any(fnmatch.fnmatch(base, p.lower()) or fnmatch.fnmatch(path, p) for p in patterns)


def time_overlaps(meta: dict, t_min: Optional[float], t_max: Optional[float]) -> bool:
    """True if a hit's time span overlaps [t_min, t_max]; None bounds are open.

    Speech and on-screen text hits span [t, end]; visual frames are instants, so
    their span is just [t, t].
    """
    if t_min is None and t_max is None:
        return True
    start = meta["t"]
    end = meta.get("end", start)
    if t_min is not None and end < t_min:
        return False
    if t_max is not None and start > t_max:
        return False
    return True


def fmt_ts(sec: float) -> str:
    h, rem = divmod(int(sec), 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


def merge_hits(hits, window: float = 3.0, top_per_video: Optional[int] = None):
    """Collapse hits from the same video within `window` seconds; keep best score."""
    if window < 0:
        raise ValueError(f"window must be >= 0, got {window}")
    if top_per_video is not None and top_per_video < 1:
        raise ValueError("top_per_video must be at least 1")
    times_by_video = {}
    out = []
    for score, meta in sorted(hits, key=lambda h: -h[0]):
        times = times_by_video.setdefault(meta["video"], [])
        if top_per_video is not None and len(times) >= top_per_video:
            continue
        if any(abs(t - meta["t"]) <= window for t in times):
            continue
        out.append((score, meta))
        times.append(meta["t"])
    return out


def _decode_video(path: str, extractor_name: str, fps: float, batch_size: int, queue):
    """Worker for --workers N: decode one video and push (path, batch, error) tuples.

    Runs in a child process, so it only touches first-party extractor plugins and
    no encoder/OCR state - the main process stays the sole owner of the heavy
    models. Batches are lists of (t, PIL frame); batch=None means end-of-video,
    error set means the video failed. BaseException is caught so a sentinel is
    always delivered and the main loop cannot deadlock on a dead worker.
    """
    try:
        extractor = get(EXTRACTORS, extractor_name, fps=fps)
        batch = []
        for t, img in extractor.frames(path):
            batch.append((t, img))
            if len(batch) >= batch_size:
                queue.put((path, batch, None))
                batch = []
        if batch:
            queue.put((path, batch, None))
        queue.put((path, None, None))  # end-of-video sentinel
    except BaseException as e:  # noqa: BLE001 - the sentinel must always go out
        try:
            queue.put((path, None, e))
        except Exception:
            pass  # dying interpreter; the main loop's liveness check handles it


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
        diarizer=None,
        diarizer_kw=None,
    ):
        self.encoder_name, self.index_name = encoder, index
        self.extractor_name, self.fps = extractor, fps
        self.encoder_kw = encoder_kw or {}
        self.encoder = get(ENCODERS, encoder, **self.encoder_kw)
        self.extractor = get(EXTRACTORS, extractor, fps=fps)
        self.index = get(INDEXES, index)
        self.batch_size = batch_size
        self.transcriber = get(TRANSCRIBERS, transcriber, **(transcriber_kw or {})) if transcriber else None
        self.diarizer = get(DIARIZERS, diarizer, **(diarizer_kw or {})) if diarizer else None
        self.transcript = TranscriptIndex()
        self.ocr = get(OCRS, ocr, **(ocr_kw or {})) if ocr else None
        self.ocr_every = ocr_every
        self.screen_text = TranscriptIndex(source="screen", file="screen_text.json")
        # path -> size, mtime and optional chapters of every video fully indexed so far (issue #20)
        self.videos = {}

    @cached_property
    def encoder(self) -> Encoder:
        """Construct a saved index's visual encoder on first use."""
        return get(ENCODERS, self.encoder_name, **self.encoder_kw)

    # ---- indexing ----
    def add_video(self, path: str, verbose=True, source: Optional[str] = None) -> int:
        """Index one local video file.

        `source`, when given, replaces the file's absolute path as the video's
        identity everywhere (frame metadata, transcripts, on-screen text and the
        manifest). It is how a downloaded temp file is indexed under its original
        http(s) URL (issue #91).
        """
        key = source if source is not None else os.path.abspath(path)
        buf, metas, n = [], [], 0
        ocr_state: dict = {}
        log.debug("decoding frames from %s", path)
        frames = self.extractor.frames(path)
        if verbose and tqdm is not None and progress_enabled():
            # disable=None hides the bar when stderr is not a TTY (pipes, CI, --json)
            frames = tqdm(frames, desc=os.path.basename(key), unit="frame", disable=None)
        for t, img in frames:
            self._read_screen_text(key, t, img, ocr_state)
            buf.append(img)
            metas.append({"video": key, "t": t})
            if len(buf) >= self.batch_size:
                self.index.add(self.encoder.encode_images(buf), metas)
                n += len(buf)
                buf, metas = [], []
        if buf:
            self.index.add(self.encoder.encode_images(buf), metas)
            n += len(buf)
        self._finish_video(path, verbose, key=key)
        if verbose:
            log.info("indexed %d frames from %s", n, key)
        return n

    def add_url(self, url: str, verbose=True, max_download_mb: int = DEFAULT_MAX_DOWNLOAD_MB) -> int:
        """Download a remote http(s) video to a temp file, index it, clean up (issue #91).

        The URL itself — not the temp path — becomes the video's identity, so
        search results, transcripts and the saved manifest all reference the
        original source. The download honours `max_download_mb` and the temp file
        is removed even when indexing or downloading fails.

        YouTube URLs (issue #7) go through yt-dlp (the `vidsearch[yt]` extra) but
        land in the same temp-file flow and are indexed under the same URL identity.
        """
        tmp = None
        try:
            if is_youtube_url(url):
                tmp, nbytes = download_youtube_to_temp(url, max_mb=max_download_mb)
            else:
                suffix = os.path.splitext(urlparse(url).path)[1].lower()
                if suffix not in VIDEO_EXT:
                    suffix = ".mp4"
                tmp, nbytes = download_to_temp(url, max_download_mb, suffix=suffix)
            if verbose:
                log.info("downloaded %s bytes from %s", nbytes, url)
            return self.add_video(tmp, verbose=verbose, source=url)
        finally:
            if tmp is not None:
                try:
                    os.remove(tmp)
                except OSError:
                    pass

    def _read_screen_text(self, video: str, t: float, img, state: dict) -> None:
        """OCR one frame if due; `state` carries the last read time and text of this video."""
        if self.ocr is None or ("t" in state and t - state["t"] < self.ocr_every):
            return
        text = self.ocr.read(img)
        if text and text != state.get("text"):  # skip the same caption repeated across frames
            self.screen_text.add(video, t, t + self.ocr_every, text)
        state.update(t=t, text=text)

    def _finish_video(self, path: str, verbose: bool, key: Optional[str] = None) -> None:
        """Per-video steps after the last frame: watermark cleanup and speech transcription.

        `key` is the video's identity (see add_video); it defaults to the file's
        absolute path and is the URL when the video was indexed from a remote source.
        """
        key = key if key is not None else os.path.abspath(path)
        if self.ocr is not None:
            wm = self._drop_watermark_words(key)
            if verbose and wm["words"]:
                log.info(
                    "dropped %s watermark word(s) and %s now-empty text segment(s) from %s",
                    wm["words"], wm["segments"], path,
                )
        if self.transcriber is not None:
            # Diarization runs before transcription so each segment can be tagged with
            # the speaker whose turn overlaps it most (issue #52). A diarization failure
            # costs only the tags: indexing continues with untagged segments.
            turns = []
            if self.diarizer is not None:
                try:
                    turns = list(self.diarizer.turns(path))
                    if verbose:
                        log.info("diarized %d speaker turn(s) from %s", len(turns), path)
                except SystemExit:
                    raise  # install hint / auth hint must reach the user
                except Exception as e:
                    if verbose:
                        log.warning("diarization failed, keeping untagged segments: %s", e)
            n_seg = 0
            for start, end, text in self.transcriber.segments(path):
                self.transcript.add(key, start, end, text,
                                    speaker=assign_speaker(turns, start, end) if turns else None)
                n_seg += 1
            if verbose:
                log.info("transcribed %d speech segments from %s", n_seg, key)
        try:  # tests (and torn files) may index paths the OS cannot stat; skip recording then
            st = os.stat(path)
        except OSError:
            st = None
        if st is not None:
            self.videos[key] = {"size": st.st_size, "mtime": st.st_mtime}
            chapters = read_chapters(path)
            if chapters:
                self.videos[key]["chapters"] = chapters

    def _already_indexed(self, path: str) -> bool:
        """True if `path` was fully indexed before and the file has not changed since.

        Older indexes have no manifest; every miss (no entry, different size or
        different mtime) means the video must be indexed again.

        Remote http(s) videos have no stat-able file, so their manifest entry is
        compared against the size the server currently reports (issue #91): a
        server that will not (or cannot) say the size forces a re-index.
        """
        if is_url(path):
            rec = self.videos.get(path)
            if not rec:
                return False
            size = remote_size(path)
            return size is not None and rec.get("size") == size
        try:
            st = os.stat(path)
        except OSError:
            return False
        rec = self.videos.get(os.path.abspath(path))
        return bool(rec) and rec.get("size") == st.st_size and rec.get("mtime") == st.st_mtime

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

    def add_path(self, path: str, workers: int = 1, incremental: bool = False,
                 save_to: Optional[str] = None, max_download_mb: int = DEFAULT_MAX_DOWNLOAD_MB) -> int:
        """Index a video file, a folder of videos, or a remote http(s) URL.

        With `incremental=True`, videos that are already in the manifest with the
        same size and mtime are skipped, so re-running on a folder only indexes
        files that are new or have changed.

        With `save_to` set (the CLI's `--resume`), the index is written back to
        that path after every successfully indexed video, so an interrupted run
        only loses the file that was being processed.

        When indexing a folder, a file that cannot be fully indexed is reported on
        stderr instead of aborting the whole run, so one broken download can no
        longer discard the work already done on the other files. Frames decoded
        before the failure stay in the index (they are valid data); the warning
        says exactly how many were kept when the backend can count them.

        With `workers >= 2`, frames are decoded for several videos in parallel
        (worker processes) while the encoder runs in this process; batches are
        encoded in folder order, so the saved index is identical to the serial run.

        An `http://` or `https://` path is downloaded to a temp file (capped by
        `max_download_mb`), indexed under its URL, and the temp file is removed
        afterwards (issue #91).
        """
        if is_url(path):
            if incremental and self._already_indexed(path):
                log.info("skipping %s (already indexed, unchanged)", path)
                return 0
            return self.add_url(path, max_download_mb=max_download_mb)
        if os.path.isdir(path):
            videos = []
            for root, _, files in os.walk(path):
                for f in sorted(files):
                    if os.path.splitext(f)[1].lower() in VIDEO_EXT:
                        fp = os.path.abspath(os.path.join(root, f))
                        if incremental and self._already_indexed(fp):
                            log.info("skipping %s (already indexed, unchanged)", f)
                            continue
                        videos.append(fp)
            if workers > 1 and len(videos) > 1:
                return self._add_videos_parallel(videos, workers, save_to)
            total, failed = 0, []
            for fp in videos:
                before = self._index_count(getattr(self, "index", None))
                try:
                    total += self.add_video(fp)
                    if save_to is not None:
                        self.save(save_to)  # checkpoint so an interrupted run only loses this file
                        log.debug("saved checkpoint to %s", save_to)
                except (SystemExit, Exception) as e:
                    failed.append(fp)
                    kept = None
                    if before is not None:
                        after = self._index_count(self.index)
                        if after is not None:
                            kept = after - before
                    if kept:
                        log.warning(
                            "%s: interrupted after %d frame(s) were indexed (kept in the index): %s",
                            os.path.basename(fp), kept, e,
                        )
                    else:
                        log.warning("skipped %s: %s", os.path.basename(fp), e)
            if failed:
                log.warning("%d file(s) could not be fully indexed; everything else was saved", len(failed))
            return total
        if incremental and self._already_indexed(path):
            log.info("skipping %s (already indexed, unchanged)", os.path.basename(path))
            return 0
        return self.add_video(path)

    def _add_videos_parallel(self, videos: List[str], workers: int, save_to: Optional[str] = None) -> int:
        """Decode several videos in worker processes; encode here, in folder order.

        OCR and transcription also run here, since this process owns the models.

        Batches arrive over a multiprocessing queue and are encoded strictly in
        submission order, so the saved index is identical to the serial run.
        Batches decoded ahead of their turn wait in memory with no fixed limit:
        the queue is drained until the head video's next batch turns up. A video
        that fails is reported on stderr with the same wording as the serial path,
        and the frames already encoded for it stay in the index. If its decoder
        is what failed, the unfinished batch is never sent, so unlike the serial
        path those frames are not OCR'd either.
        """
        import multiprocessing as mp

        workers = max(2, min(workers, len(videos)))
        ctx = mp.get_context("spawn")  # uniform on every OS, and safe around torch/cv2 threads
        queue = ctx.Queue(maxsize=4 * self.batch_size)
        total = 0
        next_idx = 0
        head = 0                 # videos[head] is the video being encoded
        buffers: dict = {}       # path -> pending batches (deque), in arrival order
        decoding: dict = {}      # path -> worker process
        finished = set()
        errors: dict = {}        # path -> why it failed (decode, OCR, encode or speech)
        encoded_count: dict = {}  # path -> frames encoded so far
        failed = []
        ocr_state: dict = {}     # for videos[head] only

        def start_next():
            nonlocal next_idx
            while next_idx < len(videos) and len(decoding) < workers:
                v = videos[next_idx]
                p = ctx.Process(
                    target=_decode_video,
                    args=(v, self.extractor_name, self.fps, self.batch_size, queue),
                    daemon=True,
                )
                p.start()
                decoding[v] = p
                next_idx += 1

        start_next()
        try:
            while head < len(videos):
                current = videos[head]
                # Encode whatever the head video already has, keeping folder order.
                buf = buffers.get(current)
                while buf:
                    batch = buf.popleft()
                    frames, metas = [], []
                    try:
                        for t, img in batch:
                            self._read_screen_text(current, t, img, ocr_state)
                            frames.append(img)
                            metas.append({"video": current, "t": t})
                        self.index.add(self.encoder.encode_images(frames), metas)
                    except (SystemExit, Exception) as e:
                        errors[current] = e
                        finished.add(current)  # drop its remaining batches
                        buffers.pop(current, None)
                        break
                    encoded_count[current] = encoded_count.get(current, 0) + len(metas)
                    total += len(metas)
                    buf = buffers.get(current)
                if current in finished and not buffers.get(current):
                    if current not in errors:
                        try:
                            self._finish_video(current, verbose=True)
                        except (SystemExit, Exception) as e:
                            errors[current] = e
                    if current in errors:
                        e = errors[current]
                        kept = encoded_count.get(current, 0)
                        if kept:
                            log.warning(
                                "%s: interrupted after %d frame(s) were indexed (kept in the index): %s",
                                os.path.basename(current), kept, e,
                            )
                        else:
                            log.warning("skipped %s: %s", os.path.basename(current), e)
                        failed.append(current)
                    else:
                        log.info("indexed %d frames from %s", encoded_count.get(current, 0), current)
                        if save_to is not None:
                            self.save(save_to)
                            log.debug("saved checkpoint to %s", save_to)
                    head += 1
                    ocr_state = {}
                    start_next()
                    continue
                # Nothing encodable for the head yet: wait for queue traffic.
                # A failed video's worker holds its slot until it ends, so the head
                # video may not be running yet; start it as soon as a slot frees up.
                if head >= next_idx:
                    start_next()
                try:
                    path, batch, err = queue.get(timeout=60)
                except Empty:
                    # A worker can only die silently if it is killed outright; turn
                    # such videos into failures so the run still finishes.
                    for v, p in list(decoding.items()):
                        if not p.is_alive():
                            errors[v] = RuntimeError(f"decoder worker exited with code {p.exitcode}")
                            finished.add(v)
                            p.join()
                            decoding.pop(v, None)
                    continue
                if err is not None:
                    errors[path] = err
                    finished.add(path)
                    p = decoding.pop(path, None)
                    if p is not None:
                        p.join()
                elif batch is None:
                    finished.add(path)  # end-of-video sentinel
                    p = decoding.pop(path, None)
                    if p is not None:
                        p.join()
                elif path not in errors:  # a failed video's worker may still be sending
                    buffers.setdefault(path, deque()).append(batch)
        finally:
            for p in list(decoding.values()):
                p.terminate()
                p.join()
            queue.close()
            queue.join_thread()
        if failed:
            log.warning("%d file(s) could not be fully indexed; everything else was saved", len(failed))
        return total

    # ---- search ----
    def _ranked_search(self, sources, k, videos, window, t_min, t_max, sort, top_per_video, hybrid=False,
                       speakers=None):
        fetch = k * 20 if videos else k * 5
        while True:
            hits = []
            unseen_scores = []
            for index, query in sources:
                batch = index.search(query, fetch)
                tail = batch[-1][0] if batch and len(batch) == fetch else None
                if videos:
                    batch = [h for h in batch if match_video(h[1]["video"], videos)]
                if t_min is not None or t_max is not None:
                    batch = [h for h in batch if time_overlaps(h[1], t_min, t_max)]
                if speakers is not None:
                    # --speaker: only speech hits carry a tag, so in every mode a hit
                    # without a matching speaker label is dropped.
                    batch = [h for h in batch if h[1].get("speaker") in speakers]
                if hybrid and index is self.index:
                    # A full keyword match should outrank the best visual frame.
                    top = max((s for s, _ in batch), default=0)
                    if tail is not None:
                        tail = 0.8 * tail / top if top > 0 else 0.8
                    batch = [(0.8 * s / top if top > 0 else 0.0, m) for s, m in batch]
                if tail is not None:
                    unseen_scores.append(tail)
                hits.extend(batch)
            ranked = merge_hits(hits, window, top_per_video)[:k]
            if top_per_video is None or not unseen_scores or k <= 0:
                break
            # In hybrid mode a deeper hit from one source can outrank a result from another.
            if len(ranked) == k and (not hybrid or ranked[-1][0] > max(unseen_scores)):
                break
            # A long video may occupy the entire first page of candidates.
            fetch *= 2

        out = []
        manifest = getattr(self, "videos", {})
        for s, m in ranked:
            r = {"score": round(s, 4), "video": m["video"], "t": m["t"], "time": fmt_ts(m["t"])}
            r["source"] = m.get("source", "visual")
            if "speaker" in m:
                r["speaker"] = m["speaker"]
            if "text" in m:
                r["text"] = m["text"]
            for start, end, title in video_chapters(manifest.get(m["video"], {})):
                if start <= m["t"] < end:
                    r["chapter"] = title
                    break
            out.append(r)
        if sort == "time":
            out.sort(key=lambda r: (r["t"], r["video"]))
        return out

    def search(self, query: str, k: int = 5, mode: str = "auto", videos: Optional[List[str]] = None,
               window: float = 3.0, t_min: Optional[float] = None, t_max: Optional[float] = None,
               sort: str = "score", top_per_video: Optional[int] = None,
               speakers: Optional[List[str]] = None) -> List[dict]:
        """mode: visual, speech, text (on-screen), hybrid, or auto (hybrid if any text index exists).
        videos: optional name/glob patterns; only hits from matching videos are returned.
        window: hits from the same video within `window` seconds are merged (best score kept).
        t_min/t_max: optional seconds; only hits overlapping that time span are returned.
        top_per_video: optional maximum number of hits from each video.
        sort: 'score' (default, best matches first) or 'time' (the top-k merged hits
        in chronological order by timestamp, then video name).
        speakers: optional labels (e.g. ['SPEAKER_00']); only speech hits tagged with one of
        them are returned. The index must have been built with --transcribe --diarize."""
        if sort not in ("score", "time"):
            raise ValueError(f"Unknown sort '{sort}'. Use score or time.")
        if mode == "auto":
            mode = "hybrid" if len(self.transcript) or len(self.screen_text) else "visual"
        if mode not in ("visual", "speech", "text", "hybrid"):
            raise ValueError(f"Unknown mode '{mode}'. Use visual, speech, text, hybrid or auto.")
        if mode == "speech" and not len(self.transcript):
            raise SystemExit("This index has no transcript. Re-index with: vidsearch index <path> --transcribe")
        if mode == "text" and not len(self.screen_text):
            raise SystemExit("This index has no on-screen text. Re-index with: vidsearch index <path> --ocr")
        if speakers:
            if not len(self.transcript):
                raise SystemExit("This index has no transcript. Re-index with: "
                                 "vidsearch index <path> --transcribe --diarize")
            tagged = {s["speaker"] for s in self.transcript.segments if "speaker" in s}
            if not tagged:
                raise SystemExit("This index has no speaker tags. Re-index with: "
                                 "vidsearch index <path> --transcribe --diarize")
            if not tagged.intersection(speakers):
                raise SystemExit(
                    f"No segments from {' or '.join(speakers)}. Speakers in this index: {', '.join(sorted(tagged))}"
                )
        sources = []
        if mode in ("visual", "hybrid"):
            sources.append((self.index, self.encoder.encode_text([query])[0]))
        if mode in ("speech", "hybrid"):
            sources.append((self.transcript, query))
        if mode in ("text", "hybrid"):
            sources.append((self.screen_text, query))
        return self._ranked_search(sources, k, videos, window, t_min, t_max, sort, top_per_video,
                                   hybrid=mode == "hybrid", speakers=speakers)

    def search_image(self, path: str, k: int = 5, videos: Optional[List[str]] = None,
                     window: float = 3.0, t_min: Optional[float] = None, t_max: Optional[float] = None,
                     sort: str = "score", top_per_video: Optional[int] = None) -> List[dict]:
        """sort: 'score' (default, best matches first) or 'time' (chronological)."""
        if sort not in ("score", "time"):
            raise ValueError(f"Unknown sort '{sort}'. Use score or time.")
        from PIL import Image, UnidentifiedImageError
        # wrap PIL's UnidentifiedImageError in SystemExit so that the CLI can catch it and print a nice message
        try:
            img = Image.open(path).convert("RGB")
        except UnidentifiedImageError:
            raise SystemExit(f"Failed to identify image file: {path}")

        q = self.encoder.encode_images([img])[0]
        return self._ranked_search([(self.index, q)], k, videos, window, t_min, t_max, sort, top_per_video)


    # ---- persistence ----
    def save(self, path: str):
        self.index.save(path)
        if len(self.transcript):
            self.transcript.save(path)
        if len(self.screen_text):
            self.screen_text.save(path)
        with open(os.path.join(path, "config.json"), "w") as f:
            json.dump(
                    {"format_version": FORMAT_VERSION,
                    "encoder": self.encoder_name,
                    "index": self.index_name,
                    "encoder_kw": self.encoder_kw,
                    "extractor": self.extractor_name,
                    "fps":  self.fps,
                    "videos": self.videos},
                    f,)

    @classmethod
    def load(cls, path: str, load_encoder: bool = True) -> "VidSearch":
        """Load a saved index from `path`.

        The encoder is constructed on first visual use, so speech-only and OCR-only
        searches do not need its weights. With `load_encoder=False`, the encoder
        remains None for metadata-only commands like `vidsearch info`.
        A broken or partial index folder surfaces as one clear one-liner instead of a
        raw KeyError/JSON traceback.
        """
        if not os.path.exists(os.path.join(path, "config.json")):
            raise SystemExit(f"No index found at '{path}'. Run: vidsearch index <video-or-folder> first.")
        obj = cls.__new__(cls)
        try:
            with open(os.path.join(path, "config.json")) as f:
                cfg = json.load(f)
            if not isinstance(cfg, dict):
                raise TypeError(f"config.json must hold a JSON object, got {type(cfg).__name__}")
            # Versioning: pre-#108 indexes carry no format_version, and v1 is the
            # first versioned schema, so a missing key loads as-is (nothing to
            # migrate). Bump FORMAT_VERSION and add a migration step here when the
            # format actually changes.
            ver = cfg.get("format_version", FORMAT_VERSION)
            if not isinstance(ver, int) or isinstance(ver, bool):
                raise TypeError(f"format_version must be an integer, got {ver!r}")
            if ver < FORMAT_VERSION:
                pass  # migration steps for older versions go here; v1 is the first
            if ver > FORMAT_VERSION:
                raise SystemExit(
                    f"Index at '{path}' was written by a newer vidsearch "
                    f"(format version {ver}, this build supports {FORMAT_VERSION}). "
                    "Upgrade vidsearch to load it."
                )
            obj.encoder_name, obj.index_name = cfg["encoder"], cfg["index"]
            obj.encoder_kw = cfg.get("encoder_kw", {})
            if not isinstance(obj.encoder_kw, dict):
                raise TypeError(f"encoder_kw must be a JSON object, got {type(obj.encoder_kw).__name__}")
            if obj.index_name not in INDEXES:
                raise KeyError(f"unknown index backend '{obj.index_name}' (available: {sorted(INDEXES)})")
            if obj.encoder_name not in ENCODERS:
                raise KeyError(f"unknown encoder '{obj.encoder_name}' (available: {sorted(ENCODERS)})")
            # Older indexes have no "extractor"/"fps" in config.json: fall back to
            # the defaults they were built with.
            obj.extractor_name = cfg.get("extractor", "fixed_fps")
            obj.fps = cfg.get("fps", 1.0)
            if obj.extractor_name not in EXTRACTORS:
                raise KeyError(f"unknown extractor '{obj.extractor_name}' (available: {sorted(EXTRACTORS)})")
            # Indexes written before incremental indexing have no manifest.
            obj.videos = cfg.get("videos", {})
            if not isinstance(obj.videos, dict):
                raise TypeError(f"videos manifest must be a JSON object, got {type(obj.videos).__name__}")
            obj.index = INDEXES[obj.index_name].load(path)
            obj.transcript = TranscriptIndex.load(path)
            obj.screen_text = TranscriptIndex.load(path, source="screen", file="screen_text.json")
        except (KeyError, TypeError, ValueError, OSError, EOFError) as e:
            reason = str(e) or e.__class__.__name__
            raise SystemExit(f"Index at '{path}' is corrupted or incomplete: {reason}") from None
        # Encoder/extractor instantiation stays outside the guard above: their own
        # errors (e.g. a failed model download) are not "corrupted index" problems.
        obj.extractor = get(EXTRACTORS, obj.extractor_name, fps=obj.fps)
        if not load_encoder:
            obj.encoder = None
        obj.batch_size = 32
        obj.ocr_every = 2.0
        obj.transcriber = None
        obj.ocr = None
        return obj
