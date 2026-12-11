# Indexing

```text
vidsearch index PATH [-o OUTPUT] [--fps FPS] [--index numpy|faiss|chroma|lancedb]
```

## What gets indexed

- `PATH` is a video file, an input directory, or an `http://` / `https://` URL (see below). The default output is `.vidsearch`.
- In a directory, files with these extensions are indexed (case-insensitive): `.avi`, `.flv`, `.m4v`, `.mkv`, `.mov`, `.mp4`, `.mpeg`, `.mpg`, `.ts`, `.webm`, `.wmv`.
- In a folder, a file that cannot be fully indexed is reported on stderr instead of aborting the run: a file that never opened is skipped, and one that fails mid-decode keeps the frames already decoded (the warning says how many). The index is still saved with everything that worked. Naming a broken file directly still fails with a clear error.

## Remote videos (http/https)

- `vidsearch index https://example.com/video.mp4` streams the video to a temp file, indexes it through the normal pipeline, and deletes the temp file afterwards - even when the download or indexing fails. Only `http://` and `https://` URLs are supported; the URL (not the temp path) is what shows up in search results, `vidsearch info` and transcripts.
- `--max-download-mb` caps how large a remote download may be (default 2000, `0` disables the cap). The server's `Content-Length` is checked before anything is downloaded, and bytes are counted while streaming, so a download that outgrows the cap is aborted with a clear error instead of filling the disk.
- `--incremental` and `--resume` work with URLs too: a URL that was already fully indexed is skipped when the server still reports the same size for it, and re-downloaded when the remote file changed.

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
