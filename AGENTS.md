# AGENTS.md

Guidelines for anyone (human or AI coding agent) contributing to **VidSearch**.
Read this before opening a PR.

## Project at a glance
| Path | Purpose |
|---|---|
| `vidsearch/core.py` | Pipeline: extract → encode → index → search. Keep it small and stable |
| `vidsearch/registry.py` | Plugin registries (`register_encoder`, `register_index`, `register_extractor`) |
| `vidsearch/encoders/` | Image/text embedding models (e.g. SigLIP) |
| `vidsearch/indexes/` | Vector stores (numpy, faiss, …) |
| `vidsearch/extractors/` | Frame sampling strategies |
| `vidsearch/cli.py` | Command-line entry point: wiring and output, no flag definitions |
| `vidsearch/cli_flags/` | One module per feature, each defining that feature's flags |
| `tests/` | Pytest suite (must run without GPU or model downloads) |

## Setup
```bash
pip install -e ".[dev,faiss]"
ruff check .
mypy
pytest
```

## Golden rules
1. **Add, don't rewrite.** New features go in as plugins. Do not change `core.py` or base interfaces unless the issue asks for it.
2. **One PR = one change.** Small, focused PRs get merged fast.
3. **Every PR passes CI**: `ruff check .`, `mypy` and `pytest` must be green.
4. **Every new plugin has a test** in `tests/` that runs offline (mock the model if needed).
5. **No breaking changes** to the CLI or the `VidSearch` Python API without discussion in an issue first.

## Code quality
| Rule | Detail |
|---|---|
| Style | Ruff (`E`, `F`, `I`), line length 120 |
| Python | Must support 3.9+ |
| Types | Type hints on public functions and methods |
| Naming | `snake_case` functions, `PascalCase` classes, plugin names lowercase (`"mobileclip"`) |
| Imports | Heavy deps (`torch`, `open_clip`, `faiss`, …) are imported **inside** the plugin's `__init__`, never at module top-level, so the core stays light |
| Dependencies | New heavy deps go under `[project.optional-dependencies]`, not core `dependencies` |
| Vectors | Encoders return `float32`, L2-normalized arrays of shape `(N, dim)` |
| Errors | User-facing errors are clear one-liners (`SystemExit("File not found: …")`), not raw tracebacks |
| Docs | Public classes/functions get a short docstring; update README if behaviour changes |
| Output | Library code logs through `logging.getLogger(__name__)` and never prints; only `cli.py` writes results and status lines |
| No dead code | No commented-out code, debug prints or unused files |

## Security
| Rule | Detail |
|---|---|
| Secrets | Never commit tokens, API keys, `.env`, or credentials. Use environment variables |
| Untrusted files | Treat videos and saved indexes as untrusted input. **No `pickle`, `eval`, `exec`, or `torch.load` without `weights_only=True`** |
| Index files | Save metadata as JSON / `.npy` only |
| Paths | Never build shell commands from user input. Use `subprocess.run([...])` with a list, never `shell=True` |
| Downloads | Only download models from official sources (Hugging Face / open_clip). Pin versions when possible |
| Network | Core features must work offline after the model is cached. No telemetry |
| Dependencies | Prefer well-maintained packages; justify any new dependency in the PR |
| Reporting | Found a vulnerability? Email mdsifatbinjibon@gmail.com instead of opening a public issue |

## Adding a plugin (example)
```python
# vidsearch/indexes/chroma_index.py
from ..registry import register_index
from .base import Index

@register_index("chroma")
class ChromaIndex(Index):
    def __init__(self):
        import chromadb  # heavy import stays inside
        ...
```
Then import it in `vidsearch/indexes/__init__.py`, add `chroma = ["chromadb"]` to optional deps, and add `tests/test_chroma_index.py`.

## Commits & PRs
| Item | Convention |
|---|---|
| Branch | `feat/<short-name>`, `fix/<short-name>`, `docs/<short-name>` |
| Commit | Imperative, short: `Add Chroma index backend`, `Fix crash on missing file` |
| PR title | Same style; link the issue: `Closes #2` |
| PR body | What changed, why, how you tested it |

## Notes for AI coding agents
- Run `ruff check .`, `mypy` and `pytest` before proposing changes.
- Do not add model weights, videos, or large files to the repo.
- Do not modify `LICENSE`, `CODE_OF_CONDUCT.md`, or CI workflows unless asked.
- Keep diffs minimal and focused on the issue.

## Be kind
Follow the [Code of Conduct](CODE_OF_CONDUCT.md). Review comments are about the code, never the person.

## Adding a command-line flag

Flags are **not** defined in `cli.py`. Each feature owns a module in `vidsearch/cli_flags/`:

```python
# vidsearch/cli_flags/myfeature.py
ORDER = 55  # where the flags appear in --help

def register(index, search) -> None:
    search.add_argument("--my-flag", help="...")
```

`register_all` discovers every module in the package and calls it in `ORDER` order, so a
new flag means **one new or edited small file**, never a shared block. Two contributors
adding unrelated flags at the same time no longer conflict.

Rules:

- Put the flag in the module it belongs to; add a new module if none fits.
- Document it on the matching page under `docs/cli/`, not in one big file.
- Read the flag in `cli.py` only where the command is actually run.
- `_shared.py` holds helpers used by several modules (`offer`, `parse_time`). Importing
  from `vidsearch.cli` inside a flag module would be a circular import.
