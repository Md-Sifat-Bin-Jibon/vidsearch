# Indexing

```text
vidsearch index PATH [-o OUTPUT] [--fps FPS] [--index numpy|faiss|chroma|lancedb]
```

## What gets indexed

- `PATH` is a video file or an input directory. The default output is `.vidsearch`.
- In a directory, files with these extensions are indexed (case-insensitive): `.avi`, `.flv`, `.m4v`, `.mkv`, `.mov`, `.mp4`, `.mpeg`, `.mpg`, `.ts`, `.webm`, `.wmv`.
- In a folder, a file that cannot be fully indexed is reported on stderr instead of aborting the run: a file that never opened is skipped, and one that fails mid-decode keeps the frames already decoded (the warning says how many). The index is still saved with everything that worked. Naming a broken file directly still fails with a clear error.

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

## Work offline

```text
vidsearch index PATH --offline
vidsearch search [QUERY] --offline
```

- `--offline` sets `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1` before any model library loads, so nothing is downloaded and the network is never contacted. Setting `HF_HUB_OFFLINE=1` yourself has the same effect.
- Models are looked up where they were stored: the default library cache, or the folder given to `--cache-dir` / `VIDSEARCH_CACHE`. If one is missing, the command stops with a short explanation instead of trying to download it; run it once without `--offline` to fetch the model.
- With `--ocr`, EasyOCR's own model downloader is switched off as well (it does not use the Hugging Face hub).
