# Indexing

```text
vidsearch index [PATH ...] [--from-list FILE] [-o OUTPUT] [--fps FPS] [--index numpy|faiss|chroma|lancedb]
```

## What gets indexed

- `PATH` is a video file, a directory, a glob pattern or an `http://` / `https://` URL (see below), and you can give several. The default output is `.vidsearch`.
- Quote glob patterns so the shell passes them through: `vidsearch index "videos/**/*.mp4"` (`**` matches any depth). A pattern that matches a folder indexes that folder; unquoted patterns expanded by bash or zsh also work.
- `--from-list FILE` indexes the paths, patterns or URLs listed in `FILE`, one per line, and can be combined with `PATH`. Blank lines and lines starting with `#` are ignored, relative paths are resolved from the list file's folder, and `--from-list -` reads the list from stdin (`find . -name "*.mp4" | vidsearch index --from-list -`). Lists written by Windows PowerShell (UTF-16 or with a BOM) are read correctly.
- A URL in the list (or among several `PATH`s) is downloaded and indexed under its URL exactly like a single URL `PATH`, with the same `--max-download-mb` cap; it is never treated as a glob, so `?` in a query string is safe. A URL that fails to download is skipped with a warning like a broken file. Lists that contain URLs ignore `--workers` and index one video at a time.
- Inputs are expanded before the model loads: a missing path, or a pattern that matches no video, stops at once with a clear error. Each file or URL is indexed once, in the order given, and `--workers`, `--incremental` and `--resume` work the same as for a folder.
- In a directory or a glob match, files with these extensions are indexed (case-insensitive): `.avi`, `.flv`, `.m4v`, `.mkv`, `.mov`, `.mp4`, `.mpeg`, `.mpg`, `.ts`, `.webm`, `.wmv`.
- When indexing a folder, a pattern or a list, a file that cannot be fully indexed is reported on stderr instead of aborting the run: a file that never opened is skipped, and one that fails mid-decode keeps the frames already decoded (the warning says how many). The index is still saved with everything that worked. A broken file given as the only `PATH` still fails with a clear error.

## Remote videos (http/https)

- `vidsearch index https://example.com/video.mp4` streams the video to a temp file, indexes it through the normal pipeline, and deletes the temp file afterwards - even when the download or indexing fails. Only `http://` and `https://` URLs are supported; the URL (not the temp path) is what shows up in search results, `vidsearch info` and transcripts.
- `--max-download-mb` caps how large a remote download may be (default 2000, `0` disables the cap). The server's `Content-Length` is checked before anything is downloaded, and bytes are counted while streaming, so a download that outgrows the cap is aborted with a clear error instead of filling the disk.
- `--incremental` and `--resume` work with URLs too: a URL that was already fully indexed is skipped when the server still reports the same size for it, and re-downloaded when the remote file changed.

## YouTube videos

- YouTube URLs (`youtube.com/watch`, `youtu.be/<id>`, `youtube.com/shorts`, `/embed`, `/live` and `music.youtube.com`) are downloaded with [yt-dlp](https://github.com/yt-dlp/yt-dlp) instead of the plain-HTTP downloader, then indexed under their original URL exactly like other remote videos. yt-dlp is an optional extra: install it with `pip install "vidsearch[yt]"`. Without it, indexing a YouTube URL fails with that install hint instead of a traceback.
- The best single-file stream (video and audio already merged) is downloaded, so ffmpeg is not required, and a `watch?v=...&list=...` URL indexes just that video, never the playlist.
- `--max-download-mb` applies here as well: it maps to yt-dlp's `--max-filesize`, so a video known to be larger than the cap is skipped with a clear error instead of being downloaded.
- `--incremental` and `--resume` re-download a YouTube URL instead of skipping it: YouTube exposes no stable size for the chosen stream, so there is no reliable way to tell an unchanged video from a re-uploaded one (the same "never wrongly skip" rule the plain-URL path follows).

## Frames and encoders

- Sampling defaults to one frame per second. `--extractor pyav` samples by timestamp, and `--extractor keyframes` decodes only keyframes (faster on long videos; `--fps` caps how many are kept); both need the `pyav` extra. `--extractor scene` keeps one frame per detected scene cut (good for slide lectures and edited videos; `--fps` caps how close kept frames can be) and needs the `scene` extra.
- Use `--encoder` to choose a registered encoder, or select a model and pretrained tag using `--model` and `--pretrained`. Besides the default `siglip`, `--encoder mobileclip` selects Apple's MobileCLIP-S1, a checkpoint family built for fast CPU indexing - the paper reports it is several times faster than ViT-B/16 at similar zero-shot accuracy (arXiv 2311.17049); measure the real gain with the frames/sec in the `indexed N frames` line.
- Encoder choices: `siglip` (default - best CPU speed/accuracy balance), `openai_clip` (the original OpenAI CLIP ViT-L/14, solid zero-shot baseline, 768-dim vectors) and `eva02_clip` (EVA02-E-14, among the most accurate open_clip checkpoints but ~4.7B parameters - needs a decent GPU and its 1024-dim vectors make indexes bigger). Bigger models are more accurate but slower and heavier on disk; any other `--model`/`--pretrained` pair from these open_clip families can be set explicitly.
- Use `--device cpu|cuda|mps` to pin the device the encoder runs on; by default it is auto-detected (CUDA, else CPU).
- `--workers N` decodes frames from several videos in parallel (worker processes) while the encoder runs in the main process. Batches are encoded in folder order, so the saved index is identical to a serial run, and files that cannot be decoded are reported per file exactly as in serial. Default is 1, the serial path.

## Index backends

- The default index is `numpy`, which memory-maps its vectors file on load so a large index does not have to fit in RAM; install the `faiss`, `chroma` or `lancedb` extra for those alternative backends.
- Saved indexes record a `format_version` in `config.json`. Loading an index written by a newer vidsearch fails with a clear message telling you to upgrade; older indexes keep loading unchanged.

## Reusing an existing index

- `--incremental` resumes from an existing index in `--out` instead of rebuilding: videos already indexed and unchanged (same path, size and mtime) are skipped and reported as `skipping NAME (already indexed, unchanged)`, while new and changed files are indexed and appended. Every fully indexed video is recorded in `config.json`, so a later `--incremental` run works even from a fresh process. The saved encoder/extractor/fps settings are reused; a changed file's new frames are appended on top of its old ones, so delete the index folder for a clean rebuild of changed videos.
- `--resume` continues an interrupted run: it loads the existing index like `--incremental`, skips videos that were already fully indexed, and writes the index back to `--out` after every video, so a killed run only loses the file that was being processed. Useful on long folders (also together with `--workers`).
