# Searching

```text
vidsearch search [QUERY] [--db INDEX] [-k RESULTS] [--mode MODE] [--json]
```

- Search modes are `auto`, `visual`, `speech`, `text`, and `hybrid`. The default database is `.vidsearch`, and the default result count is five.
- Use `--image PATH` **instead of** the text query for similarity search with an image file. Without text or an image, the CLI prompts for queries interactively.
- Bangla text in speech and on-screen segments is normalized before matching: Unicode NFC, zero-width joiners removed, and common inflectional endings stripped on both the query and the segments - so a query for সোনা also matches সোনার, and বই matches বইগুলো or বইটি. English tokens are unchanged.

## Narrowing the results

- Repeat `--video NAME_OR_GLOB` to limit the set of searched videos. Quote wildcard values to prevent your shell from expanding them.
- Use `--speaker SPEAKER_00` to restrict results to one speaker (repeat for several). Speech segments carry speaker labels when the index was built with `--transcribe --diarize`.
- `--top-per-video N` returns at most N hits per video, so one long video cannot fill every result slot.
- Use `--from TIME` and `--to TIME` to restrict results to a time span. `TIME` accepts seconds (`90.5`), `mm:ss` (`1:30`) or `hh:mm:ss` (`1:02:05`). Speech and on-screen text hits are kept when they overlap the span.

## Ordering and merging

- Hits from the same video that land within 3 seconds of each other are merged into one (best score wins). Change that with `--window SECONDS`, e.g. `--window 0` to keep every frame hit.
- Results are sorted by score by default. Use `--sort time` to list the top matches in chronological order instead.
- When the best score is very low, a `No strong match found` hint is printed to stderr with suggestions; `--json` output is never affected.
