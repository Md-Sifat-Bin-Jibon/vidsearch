## What does this PR do?
Adds `--min-score` to `vidsearch search` (default 0.1) and prints `No good match found.` instead of returning unrelated frames when every hit scores below the threshold.

## Why (Fixes #15)
A search over an index that contains nothing like the query still returned the nearest frames, so the user could not tell "found it" from "nothing relevant".

## How
- `vidsearch/cli.py`: `_print_results` drops hits scoring below `--min-score`; when everything is dropped it prints `No good match found.` (an empty result set still prints the unchanged `No matches found.`). If the best hit is below the threshold, every hit is, so the message shows instead of unrelated frames.
- `--json` prints the filtered list, so `[]` means "no good match" and stays valid JSON.
- `--min-score 0` restores the old show-everything behavior. The default 0.1 sits just under the README's own example scores for real matches (0.171 / 0.183).
- Applies to both text and `--image` searches.

## Type
- [x] Bug fix

## Checklist
- [x] `ruff check . && pytest` passes (25 passed, including 6 new tests in `tests/test_min_score.py`)
- [x] Added/updated tests

Fixes #15
