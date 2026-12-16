# Output

- In a terminal, each result's file name is a clickable `file://` link (OSC 8) that opens the video. Output stays plain when piped or with `--no-links`.
- `--no-color`, or a non-empty `NO_COLOR` environment variable, prints the score bars as plain `#` and leaves out the emoji source tags.
- Add `--json` for machine-readable results.
- Add `--format TEMPLATE` to print exactly one line per hit, for shell pipelines that need one or two fields. See [Custom output lines](#custom-output-lines).
- `--html PATH` writes a report with thumbnails.
- `--csv PATH` writes the results as a spreadsheet (rank, timestamp, video, source, score, transcript snippet) and `--srt PATH` writes them as SRT entries usable as chapter markers in video players.
- `--export DIRECTORY` needs FFmpeg to save a short clip around each hit.

## Custom output lines

`--format` prints one line per hit from a template, with no score bars, icons or other text on stdout:

```bash
vidsearch search "dog" --format "{time} {video} {score}"
vidsearch search "dog" --format "{path}" | sort -u          # every video with a hit
vidsearch search "dog" --format "{seconds:.0f},{score:.3f}"  # format specs work as in Python
```

| Field | Value |
|---|---|
| `time` | Timestamp as `m:ss` or `h:mm:ss` |
| `seconds` | Timestamp in seconds |
| `video` | Video file name |
| `path` | Full path or URL of the video |
| `score` | Similarity score |
| `source` | What matched: `visual`, `speech` or `screen` |
| `text` | Matching transcript or on-screen text (empty for visual hits) |

- An unknown field stops with an error that lists the valid names, before the index is loaded.
- In a terminal, `{video}` is a clickable link like in the default output; `--no-links` turns that off.
- "No matches found." and the weak-match hint go to stderr, so stdout holds only the formatted lines.
- `--format` cannot be combined with `--json`. `--csv`, `--srt`, `--html` and `--export` still work alongside it.
