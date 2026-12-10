# Command-line reference

Run `vidsearch index --help` or `vidsearch search --help` for the complete list of flags.

| Page | Covers |
| --- | --- |
| [Indexing](indexing.md) | `vidsearch index`: paths, encoders, extractors, `--workers`, `--incremental`, `--resume` |
| [Speech and on-screen text](speech-ocr.md) | `--transcribe`, `--ocr` and their options |
| [Searching](search.md) | `vidsearch search`: modes, filters, time ranges, result merging |
| [Output](output.md) | `--json`, `--html`, `--csv`, `--srt`, `--export`, clickable links |
| [Inspect and diagnose](inspect.md) | `vidsearch info`, `vidsearch doctor` |
| [Shell completion](completion.md) | Tab completion for flags and values |

## Adding a flag

Flags live in `vidsearch/cli_flags/`, one module per feature. Add yours to the module it
belongs to, document it on the matching page above, and nothing else needs touching -
see [CONTRIBUTING.md](https://github.com/Md-Sifat-Bin-Jibon/vidsearch/blob/main/CONTRIBUTING.md).
