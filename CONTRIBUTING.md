# Contributing to VidSearch 🎬

Thanks for helping! Every PR counts, from typo fixes to new models.

## Setup
```bash
git clone https://github.com/Md-Sifat-Bin-Jibon/vidsearch && cd vidsearch
pip install -e ".[dev,faiss]"
pytest
```

## Add a plugin (most common PR)
| Type | Steps |
|---|---|
| Encoder | Create `vidsearch/encoders/<name>.py`, subclass `Encoder`, add `@register_encoder("<name>")`, import it in `encoders/__init__.py` |
| Index | Same, in `vidsearch/indexes/` with `@register_index` |
| Extractor | Same, in `vidsearch/extractors/` with `@register_extractor` |

Add a test in `tests/` and open a PR.

## Rules
- One feature per PR
- `ruff check . && mypy && pytest` must pass
- Be kind (see [Code of Conduct](CODE_OF_CONDUCT.md))

## Optional: pre-commit hooks
```bash
pip install pre-commit
pre-commit install
```
Every commit then runs `ruff` (with autofix), an end-of-file fixer and a trailing-whitespace fixer, so style never reaches review. Run all hooks once against the whole repo with `pre-commit run --all-files`.

Read [AGENTS.md](AGENTS.md) for code quality and security rules.

Start with issues labeled `good first issue`.
