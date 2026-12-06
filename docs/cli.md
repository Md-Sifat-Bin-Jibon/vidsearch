# Command-line reference

Run `vidsearch index --help` or `vidsearch search --help` for the complete list of flags.

## Build an index

```text
vidsearch index PATH [-o OUTPUT] [--fps FPS] [--index numpy|faiss|chroma]
```

- `PATH` is a video file or an input directory. The default output is `.vidsearch`.
- In a directory, files with these extensions are indexed (case-insensitive): `.avi`, `.flv`, `.m4v`, `.mkv`, `.mov`, `.mp4`, `.mpeg`, `.mpg`, `.ts`, `.webm`, `.wmv`.
- Sampling defaults to one frame per second. Use `--encoder` to choose a registered encoder, or select a model and pretrained tag using `--model` and `--pretrained`.
- The default index is `numpy`; install the `faiss` or `chroma` extra for those alternative backends.
- `--transcribe` requires the `speech` extra, and `--ocr` requires the `ocr` extra.

## Search an index

```text
vidsearch search [QUERY] [--db INDEX] [-k RESULTS] [--mode MODE] [--json]
```

- Search modes are `auto`, `visual`, `speech`, `text`, and `hybrid`. The default database is `.vidsearch`, and the default result count is five.
- Hits from the same video that land within 3 seconds of each other are merged into one (best score wins). Change that with `--window SECONDS`, e.g. `--window 0` to keep every frame hit.
- Use `--image PATH` **instead of** the text query for similarity search with an image file. Without text or an image, the CLI prompts for queries interactively.
- Repeat `--video NAME_OR_GLOB` to limit the set of searched videos. Quote wildcard values to prevent your shell from expanding them.
- Add `--json` for machine-readable results. `--export DIRECTORY` needs FFmpeg to save a short clip around each hit.
