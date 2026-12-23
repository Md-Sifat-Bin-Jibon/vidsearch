# Output

- In a terminal, each result's file name is a clickable `file://` link (OSC 8) that opens the video. Output stays plain when piped or with `--no-links`.
- `--no-color`, or a non-empty `NO_COLOR` environment variable, prints the score bars as plain `#` and leaves out the emoji source tags.
- Add `--json` for machine-readable results.
- Add `--json-thumbs` with `--json` to include a small JPEG preview (`"thumb"`, a base64 data URI up to 160 px on the long edge) in each hit. Hits whose frame can't be read, such as remote URLs, have no `"thumb"` key.
- Add `--format TEMPLATE` to print exactly one line per hit, for shell pipelines that need one or two fields. See [Custom output lines](#custom-output-lines).
- `--html PATH` writes a report with thumbnails.
- `--csv PATH` writes the results as a spreadsheet (rank, timestamp, video, source, score, transcript snippet) and `--srt PATH` writes them as SRT entries usable as chapter markers in video players.
- `--export DIRECTORY` needs FFmpeg to save a short clip around each hit.

## Messages

- Status lines such as `indexed 120 frames from lecture.mp4`, `saved index to .vidsearch` or `exported clips/01_a_3s.mp4` go to **stderr**, so results on stdout stay clean when you pipe them.
- `-q` / `--quiet` shows only warnings and errors (for example a file that was skipped or interrupted) and hides the progress bar. `-v` / `--verbose` adds debug details. The two cannot be combined, and both are available on `index` and `search`.
- Results, `--json` output and the `No matches found.` line are never affected by either flag.

## Exit codes

`vidsearch` exits with a code that scripts can check without parsing the output:

| Code | Meaning |
|---|---|
| `0` | Success. For `search`, at least one hit was found |
| `1` | `search` ran fine but found no matches (`--json` still prints `[]`) |
| `2` | Usage or runtime error, such as a bad flag or a missing index |

```bash
if vidsearch search "dog" --json > hits.json; then
  echo "found something"
elif [ $? -eq 1 ]; then
  echo "no matches"
else
  echo "error"
fi
```

The interactive prompt (`vidsearch search` with no query) exits `0` when you leave it.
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
