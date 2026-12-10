# Command-line reference

Run `vidsearch index --help` or `vidsearch search --help` for the complete list of flags.

## Build an index

```text
vidsearch index PATH [-o OUTPUT] [--fps FPS] [--index numpy|faiss|chroma|lancedb]
```

- `PATH` is a video file or an input directory. The default output is `.vidsearch`.
- In a directory, files with these extensions are indexed (case-insensitive): `.avi`, `.flv`, `.m4v`, `.mkv`, `.mov`, `.mp4`, `.mpeg`, `.mpg`, `.ts`, `.webm`, `.wmv`.
- Sampling defaults to one frame per second. `--extractor pyav` samples by timestamp, and `--extractor keyframes` decodes only keyframes (faster on long videos; `--fps` caps how many are kept); both need the `pyav` extra. Use `--encoder` to choose a registered encoder, or select a model and pretrained tag using `--model` and `--pretrained`. Besides the default `siglip`, `--encoder mobileclip` selects Apple's MobileCLIP-S1, a checkpoint family built for fast CPU indexing - the paper reports it is several times faster than ViT-B/16 at similar zero-shot accuracy (arXiv 2311.17049); measure the real gain with the frames/sec in the `indexed N frames` line.
- Use `--device cpu|cuda|mps` to pin the device the encoder runs on; by default it is auto-detected (CUDA, else CPU).
- The default index is `numpy`, which memory-maps its vectors file on load so a large index does not have to fit in RAM; install the `faiss`, `chroma` or `lancedb` extra for those alternative backends.
- `--transcribe` requires the `speech` extra, and `--ocr` requires the `ocr` extra.
- `--workers N` decodes frames from several videos in parallel (worker processes) while the encoder runs in the main process. Batches are encoded in folder order, so the saved index is identical to a serial run, and files that cannot be decoded are reported per file exactly as in serial. Default is 1, the serial path.
- In a folder, a file that cannot be fully indexed is reported on stderr instead of aborting the run: a file that never opened is skipped, and one that fails mid-decode keeps the frames already decoded (the warning says how many). The index is still saved with everything that worked. Naming a broken file directly still fails with a clear error.
- With `--ocr`, words that appear in more than 60% of a video's on-screen text segments are treated as watermarks (channel handles, series titles) and dropped; segments left without any text are removed too.
- Saved indexes record a `format_version` in `config.json`. Loading an index written by a newer vidsearch fails with a clear message telling you to upgrade; older indexes keep loading unchanged.
- `--incremental` resumes from an existing index in `--out` instead of rebuilding: videos already indexed and unchanged (same path, size and mtime) are skipped and reported as `skipping NAME (already indexed, unchanged)`, while new and changed files are indexed and appended. Every fully indexed video is recorded in `config.json`, so a later `--incremental` run works even from a fresh process. The saved encoder/extractor/fps settings are reused; a changed file's new frames are appended on top of its old ones, so delete the index folder for a clean rebuild of changed videos.
- `--resume` continues an interrupted run: it loads the existing index like `--incremental`, skips videos that were already fully indexed, and writes the index back to `--out` after every video, so a killed run only loses the file that was being processed. Useful on long folders (also together with `--workers`).

## Inspect an index

```text
vidsearch info [--db INDEX]
```

- Prints the encoder, index backend, extractor and fps, frame and video counts, speech and on-screen text segment counts, size on disk, and a per-video frame table with the covered time span.
- It reads only metadata (`config.json`, vector metas, transcripts), so it never downloads or runs the encoder model.

## Check your environment

```text
vidsearch doctor
```

- Prints the VidSearch, Python and platform versions, the installed torch version, whether CUDA or MPS is available, whether `ffmpeg` is on your `PATH`, which optional extras are installed (with the `pip install` command for every missing one) and the size of your model cache. Paste it into bug reports.
- It never downloads a model or opens an index, and it always exits with status 0: it reports problems instead of failing on them.
- The model cache is the shared Hugging Face folder (`HF_HUB_CACHE`, else `HF_HOME/hub`, else `~/.cache/huggingface/hub`), so its size includes models used by other tools too.

## Search an index

```text
vidsearch search [QUERY] [--db INDEX] [-k RESULTS] [--mode MODE] [--json]
```

- Search modes are `auto`, `visual`, `speech`, `text`, and `hybrid`. The default database is `.vidsearch`, and the default result count is five.
- Bangla text in speech and on-screen segments is normalized before matching: Unicode NFC, zero-width joiners removed, and common inflectional endings stripped on both the query and the segments - so a query for সোনা also matches সোনার, and বই matches বইগুলো or বইটি. English tokens are unchanged.
- Hits from the same video that land within 3 seconds of each other are merged into one (best score wins). Change that with `--window SECONDS`, e.g. `--window 0` to keep every frame hit.
- Use `--image PATH` **instead of** the text query for similarity search with an image file. Without text or an image, the CLI prompts for queries interactively.
- Repeat `--video NAME_OR_GLOB` to limit the set of searched videos. Quote wildcard values to prevent your shell from expanding them.
- Use `--from TIME` and `--to TIME` to restrict results to a time span. `TIME` accepts seconds (`90.5`), `mm:ss` (`1:30`) or `hh:mm:ss` (`1:02:05`). Speech and on-screen text hits are kept when they overlap the span.
- Results are sorted by score by default. Use `--sort time` to list the top matches in chronological order instead.
- In a terminal, each result's file name is a clickable `file://` link (OSC 8) that opens the video. Output stays plain when piped or with `--no-links`.
- Add `--json` for machine-readable results. `--export DIRECTORY` needs FFmpeg to save a short clip around each hit.
- When the best score is very low, a `No strong match found` hint is printed to stderr with suggestions; `--json` output is never affected.
- `--csv PATH` writes the results as a spreadsheet (rank, timestamp, video, source, score, transcript snippet) and `--srt PATH` writes them as SRT entries usable as chapter markers in video players.

## Shell completion

Tab completion for subcommands, flags and values such as `--index`, `--extractor`, `--encoder`, `--device`, `--whisper-model` and `--mode` comes from [argcomplete](https://github.com/kislyuk/argcomplete). Install the `completion` extra:

```sh
pip install "vidsearch[completion]"
```

Then add one line to your shell's startup file and open a new shell.

bash (`~/.bashrc`) or zsh (`~/.zshrc`):

```sh
eval "$(register-python-argcomplete vidsearch)"
```

fish (`~/.config/fish/config.fish`):

```fish
register-python-argcomplete --shell fish vidsearch | source
```

PowerShell (`$PROFILE`):

```powershell
register-python-argcomplete --shell powershell vidsearch | Out-String | Invoke-Expression
```

- In zsh, run `autoload -U compinit && compinit` before the `eval` line if your configuration does not already do it.
- Completion works for the `vidsearch` command; `python -m vidsearch` is not completed.
- Without the extra, `vidsearch` behaves exactly as before.