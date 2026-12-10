# Indexing

```text
vidsearch index [PATH ...] [--from-list FILE] [-o OUTPUT] [--fps FPS] [--index numpy|faiss|chroma|lancedb]
```

## What gets indexed

- `PATH` is a video file, a directory or a glob pattern, and you can give several. The default output is `.vidsearch`.
- Quote glob patterns so the shell passes them through: `vidsearch index "videos/**/*.mp4"` (`**` matches any depth). A pattern that matches a folder indexes that folder; unquoted patterns expanded by bash or zsh also work.
- `--from-list FILE` indexes the paths or patterns listed in `FILE`, one per line, and can be combined with `PATH`. Blank lines and lines starting with `#` are ignored, relative paths are resolved from the list file's folder, and `--from-list -` reads the list from stdin (`find . -name "*.mp4" | vidsearch index --from-list -`). Lists written by Windows PowerShell (UTF-16 or with a BOM) are read correctly.
- Inputs are expanded before the model loads: a missing path, or a pattern that matches no video, stops at once with a clear error. Each file is indexed once, in the order given, and `--workers`, `--incremental` and `--resume` work the same as for a folder.
- In a directory or a glob match, files with these extensions are indexed (case-insensitive): `.avi`, `.flv`, `.m4v`, `.mkv`, `.mov`, `.mp4`, `.mpeg`, `.mpg`, `.ts`, `.webm`, `.wmv`.
- When indexing a folder, a pattern or a list, a file that cannot be fully indexed is reported on stderr instead of aborting the run: a file that never opened is skipped, and one that fails mid-decode keeps the frames already decoded (the warning says how many). The index is still saved with everything that worked. A broken file given as the only `PATH` still fails with a clear error.

## Frames and encoders

- Sampling defaults to one frame per second. `--extractor pyav` samples by timestamp, and `--extractor keyframes` decodes only keyframes (faster on long videos; `--fps` caps how many are kept); both need the `pyav` extra.
- Use `--encoder` to choose a registered encoder, or select a model and pretrained tag using `--model` and `--pretrained`. Besides the default `siglip`, `--encoder mobileclip` selects Apple's MobileCLIP-S1, a checkpoint family built for fast CPU indexing - the paper reports it is several times faster than ViT-B/16 at similar zero-shot accuracy (arXiv 2311.17049); measure the real gain with the frames/sec in the `indexed N frames` line.
- Use `--device cpu|cuda|mps` to pin the device the encoder runs on; by default it is auto-detected (CUDA, else CPU).
- `--workers N` decodes frames from several videos in parallel (worker processes) while the encoder runs in the main process. Batches are encoded in folder order, so the saved index is identical to a serial run, and files that cannot be decoded are reported per file exactly as in serial. Default is 1, the serial path.

## Index backends

- The default index is `numpy`, which memory-maps its vectors file on load so a large index does not have to fit in RAM; install the `faiss`, `chroma` or `lancedb` extra for those alternative backends.
- Saved indexes record a `format_version` in `config.json`. Loading an index written by a newer vidsearch fails with a clear message telling you to upgrade; older indexes keep loading unchanged.

## Reusing an existing index

- `--incremental` resumes from an existing index in `--out` instead of rebuilding: videos already indexed and unchanged (same path, size and mtime) are skipped and reported as `skipping NAME (already indexed, unchanged)`, while new and changed files are indexed and appended. Every fully indexed video is recorded in `config.json`, so a later `--incremental` run works even from a fresh process. The saved encoder/extractor/fps settings are reused; a changed file's new frames are appended on top of its old ones, so delete the index folder for a clean rebuild of changed videos.
- `--resume` continues an interrupted run: it loads the existing index like `--incremental`, skips videos that were already fully indexed, and writes the index back to `--out` after every video, so a killed run only loses the file that was being processed. Useful on long folders (also together with `--workers`).
