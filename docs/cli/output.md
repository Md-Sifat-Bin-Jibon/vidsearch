# Output

- In a terminal, each result's file name is a clickable `file://` link (OSC 8) that opens the video. Output stays plain when piped or with `--no-links`.
- Add `--json` for machine-readable results. Add `--json-thumbs` to include a small base64 JPEG thumbnail (`thumb`) per hit.
- `--html PATH` writes a report with thumbnails.
- `--csv PATH` writes the results as a spreadsheet (rank, timestamp, video, source, score, transcript snippet) and `--srt PATH` writes them as SRT entries usable as chapter markers in video players.
- `--export DIRECTORY` needs FFmpeg to save a short clip around each hit.
