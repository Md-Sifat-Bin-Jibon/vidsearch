# Output

- In a terminal, each result's file name is a clickable `file://` link (OSC 8) that opens the video. Output stays plain when piped or with `--no-links`.
- `--no-color`, or a non-empty `NO_COLOR` environment variable, prints the score bars as plain `#` and leaves out the emoji source tags.
- Add `--json` for machine-readable results.
- `--html PATH` writes a report with thumbnails.
- `--csv PATH` writes the results as a spreadsheet (rank, timestamp, video, source, score, transcript snippet) and `--srt PATH` writes them as SRT entries usable as chapter markers in video players.
- `--export DIRECTORY` needs FFmpeg to save a short clip around each hit.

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
