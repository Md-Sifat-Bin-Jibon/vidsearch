# Output

- In a terminal, each result's file name is a clickable `file://` link (OSC 8) that opens the video. Output stays plain when piped or with `--no-links`.
- `--no-color`, or a non-empty `NO_COLOR` environment variable, prints the score bars as plain `#` and leaves out the emoji source tags.
- Add `--json` for machine-readable results.
- `--html PATH` writes a report with thumbnails.
- `--csv PATH` writes the results as a spreadsheet (rank, timestamp, video, source, score, transcript snippet) and `--srt PATH` writes them as SRT entries usable as chapter markers in video players.
- `--export DIRECTORY` needs FFmpeg to save a short clip around each hit.

## Messages

- Status lines such as `indexed 120 frames from lecture.mp4`, `saved index to .vidsearch` or `exported clips/01_a_3s.mp4` go to **stderr**, so results on stdout stay clean when you pipe them.
- `-q` / `--quiet` shows only warnings and errors (for example a file that was skipped or interrupted) and hides the progress bar. `-v` / `--verbose` adds debug details. The two cannot be combined, and both are available on `index` and `search`.
- Results, `--json` output and the `No matches found.` line are never affected by either flag.
