# Output

- In a terminal, each result's file name is a clickable `file://` link (OSC 8) that opens the video. Output stays plain when piped or with `--no-links`.
- `--no-color`, or a non-empty `NO_COLOR` environment variable, prints the score bars as plain `#` and leaves out the emoji source tags.
- Add `--json` for machine-readable results.
- Add `--json-thumbs` with `--json` to include a small JPEG preview (`"thumb"`, a base64 data URI up to 160 px on the long edge) in each hit. Hits whose frame can't be read, such as remote URLs, have no `"thumb"` key.
- `--html PATH` writes a report with thumbnails.
- `--csv PATH` writes the results as a spreadsheet (rank, timestamp, video, source, score, transcript snippet) and `--srt PATH` writes them as SRT entries usable as chapter markers in video players.
- `--export DIRECTORY` needs FFmpeg to save a short clip around each hit.
