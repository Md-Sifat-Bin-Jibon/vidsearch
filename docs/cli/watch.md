# Watching a folder

```text
vidsearch watch FOLDER [--db INDEX] [--settle SECONDS] [index flags]
```

`vidsearch watch` keeps an index up to date with a folder: it indexes the videos already there, then keeps running and indexes every new video a few seconds after it lands. Press Ctrl+C to stop.

It needs the `watch` extra, which installs [watchdog](https://github.com/gorakhargosh/watchdog):

```sh
pip install "vidsearch[watch]"
```

Without it, `vidsearch watch` exits with that install hint before any model is loaded.

## How it works

- At start-up, the whole folder (subfolders included) is indexed like `vidsearch index FOLDER --resume`: videos already in the index and unchanged (same path, size and mtime) are skipped, and the index is saved to `--db` after every video.
- After that, every new or renamed video file triggers the same pass again, so only the new files are indexed. Only the [video extensions `vidsearch index` accepts](indexing.md#what-gets-indexed) count; other files are ignored.
- A video is indexed only once its size has stopped changing for `--settle` seconds (default 2). A file that is still being copied, downloaded or exported is not indexed half-written. Raise `--settle` for slow network drives.
- Renames count as new files, so tools that write `video.mp4.part` and rename it at the end (browsers, `rsync`, many exporters) are picked up once the final name appears.
- A file that fails to index is reported on stderr and the watcher keeps running, as in `vidsearch index` on a folder.
- Ctrl+C stops the watcher cleanly. The index on disk is the one saved after the last finished video; a video interrupted half-way is indexed again next time.

## The index it uses

- If `--db` (default `.vidsearch`) already holds an index, it is loaded and its saved encoder, extractor and fps are reused: `--encoder`, `--extractor`, `--fps` and the other index flags are ignored, as with `vidsearch index --incremental`.
- Otherwise a new index is created from the same flags `vidsearch index` takes: `--encoder`, `--index`, `--model`, `--pretrained`, `--device`, `--extractor`, `--fps`, `--workers` and `--cache-dir`. Their [defaults](index.md#default-flags) come from the `[index]` section of `.vidsearch.toml` and the `VIDSEARCH_INDEX_*` environment variables, exactly as for `vidsearch index`.
- `--transcribe` and `--ocr` (with `--whisper-model`, `--language`, `--ocr-langs` and `--ocr-every`) add [speech and on-screen text](speech-ocr.md) for the videos it indexes. Saved indexes do not remember them, so pass them again on every run, as with `vidsearch index --incremental`.

```sh
vidsearch watch ./videos --db .vidsearch
vidsearch watch ./lectures --db lectures-index --extractor scene --transcribe
```

## Known limitations

- **Overwritten videos are duplicated.** A video replaced in place (for example, re-exported under the same name) is indexed again, but its old frames stay in the index, because no index backend can delete vectors yet. Results for that video may show up twice. Rebuild the index with `vidsearch index` to clean it up.
- **A copy that starts during a re-scan can be indexed early.** Each update re-scans the whole folder. If a second video starts copying while that pass is running, it can be indexed before the copy finishes, then indexed again once it completes (which duplicates its frames, as above). Copying videos in one at a time, or into a temporary name that is renamed at the end, avoids it.
- Deleting a video from the folder does not remove it from the index.
