# Command-line reference

Run `vidsearch index --help` or `vidsearch search --help` for the complete list of flags.

## Build an index

```text
vidsearch index PATH [-o OUTPUT] [--fps FPS] [--index numpy|faiss|chroma]
```

- `PATH` is a video file or an input directory. The default output is `.vidsearch`.
- In a directory, files with these extensions are indexed (case-insensitive): `.avi`, `.flv`, `.m4v`, `.mkv`, `.mov`, `.mp4`, `.mpeg`, `.mpg`, `.ts`, `.webm`, `.wmv`.
- Sampling defaults to one frame per second. `--extractor pyav` samples by timestamp, and `--extractor keyframes` decodes only keyframes (faster on long videos; `--fps` caps how many are kept); both need the `pyav` extra. Use `--encoder` to choose a registered encoder, or select a model and pretrained tag using `--model` and `--pretrained`.
- Use `--device cpu|cuda|mps` to pin the device the encoder runs on; by default it is auto-detected (CUDA, else CPU).
- The default index is `numpy`, which memory-maps its vectors file on load so a large index does not have to fit in RAM; install the `faiss` or `chroma` extra for those alternative backends.
- `--transcribe` requires the `speech` extra, and `--ocr` requires the `ocr` extra.
- In a folder, a file that cannot be fully indexed is reported on stderr instead of aborting the run: a file that never opened is skipped, and one that fails mid-decode keeps the frames already decoded (the warning says how many). The index is still saved with everything that worked. Naming a broken file directly still fails with a clear error.
- With `--ocr`, words that appear in more than 60% of a video's on-screen text segments are treated as watermarks (channel handles, series titles) and dropped; segments left without any text are removed too.
- `--resume` continues an interrupted run: when the output index already exists it is loaded first, files that are already indexed are skipped with a short note, and the index is saved after every successfully indexed video, so a crash can only lose the file that was being processed. Pass the same `--transcribe` / `--ocr` flags as the original run so the remaining files are processed the same way.

## Inspect an index

```text
vidsearch info [--db INDEX]
```

- Prints the encoder, index backend, extractor and fps, frame and video counts, speech and on-screen text segment counts, size on disk, and a per-video frame table with the covered time span.
- It reads only metadata (`config.json`, vector metas, transcripts), so it never downloads or runs the encoder model.

## Search an index

```text
vidsearch search [QUERY] [--db INDEX] [-k RESULTS] [--mode MODE] [--json]
```

- Search modes are `auto`, `visual`, `speech`, `text`, and `hybrid`. The default database is `.vidsearch`, and the default result count is five.
- Hits from the same video that land within 3 seconds of each other are merged into one (best score wins). Change that with `--window SECONDS`, e.g. `--window 0` to keep every frame hit.
- Use `--image PATH` **instead of** the text query for similarity search with an image file. Without text or an image, the CLI prompts for queries interactively.
- Repeat `--video NAME_OR_GLOB` to limit the set of searched videos. Quote wildcard values to prevent your shell from expanding them.
- Use `--from TIME` and `--to TIME` to restrict results to a time span. `TIME` accepts seconds (`90.5`), `mm:ss` (`1:30`) or `hh:mm:ss` (`1:02:05`). Speech and on-screen text hits are kept when they overlap the span.
- Add `--json` for machine-readable results. `--export DIRECTORY` needs FFmpeg to save a short clip around each hit.
- When the best score is very low, a `No strong match found` hint is printed to stderr with suggestions; `--json` output is never affected.
