# Searching

```text
vidsearch search [QUERY] [--db INDEX] [-k RESULTS] [--offset N] [--mode MODE] [--json]
```

- Search modes are `auto`, `visual`, `speech`, `text`, and `hybrid`. The default database is `.vidsearch`, and the default result count is five.
- With `--mode speech` or `--mode text`, searches use the saved transcript or on-screen text without loading or downloading visual model weights.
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

## Paging

- Use `--offset N` with `-k K` to skip the first N hits and return up to K more. N must be a non-negative integer and defaults to 0; `--offset 10 -k 10` asks for the second page. Omitting `--offset` or passing `--offset 0` behaves like before.
- Pagination is applied last: filtering (`--video`, `--from`, `--to`), merging (`--window`), the per-video cap (`--top-per-video`), and ordering (`--sort`) all happen before the offset is skipped. This also works for interactive queries and `--image` search.
- With `--sort time`, candidates are still selected by relevance before the chronological sort, and each page recomputes its own `N+K` candidate set. Paging can therefore move hits between pages or repeat them. For a stable chronological view, fetch the whole set you need in a single query (a large enough `-k` plus a narrow time range) instead of paging.
