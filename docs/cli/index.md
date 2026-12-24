# Command-line reference

Run `vidsearch index --help` or `vidsearch search --help` for the complete list of flags.

| Page | Covers |
| --- | --- |
| [Indexing](indexing.md) | `vidsearch index`: paths, `--dry-run`, encoders, extractors, `--workers`, `--incremental`, `--resume` |
| [Watching a folder](watch.md) | `vidsearch watch`: index new videos as they arrive, `--settle`, known limitations |
| [Speech and on-screen text](speech-ocr.md) | `--transcribe`, `--ocr` and their options |
| [Searching](search.md) | `vidsearch search`: modes, filters, time ranges, result merging |
| [Output](output.md) | `--json`, `--html`, `--csv`, `--srt`, `--export`, clickable links |
| [Inspect and diagnose](inspect.md) | `vidsearch info`, `vidsearch doctor` |
| [Shell completion](completion.md) | Tab completion for flags and values |

## Adding a flag

Flags live in `vidsearch/cli_flags/`, one module per feature. Add yours to the module it
belongs to, document it on the matching page above, and nothing else needs touching -
see [CONTRIBUTING.md](https://github.com/Md-Sifat-Bin-Jibon/vidsearch/blob/main/CONTRIBUTING.md).

## Default flags

Save `.vidsearch.toml` in the directory where you run VidSearch:

```toml
[index]
fps = 2
encoder = "mobileclip"

[search]
k = 10
mode = "hybrid"
```

If the project file is absent, VidSearch looks for `vidsearch/config.toml` under
`$XDG_CONFIG_HOME` (by default `~/.config`, or `%APPDATA%` on Windows). Files
are not merged. `vidsearch info` shows the file in use, if any.

The four keys above are supported. Use a positive frame rate, a registered
encoder, a positive integer for `k`, and a [search mode](search.md). The entire
file is checked, including unused sections. Paths and output flags stay on the
command line. These defaults do not change the Python API or saved indexes.

Explicit flags win over `VIDSEARCH_INDEX_FPS`, `VIDSEARCH_INDEX_ENCODER`,
`VIDSEARCH_SEARCH_K` and `VIDSEARCH_SEARCH_MODE`. Environment values override
the file, which overrides built-in defaults. For example, with the file above,
`VIDSEARCH_SEARCH_K=8 vidsearch search "cat" -k 5` requests five hybrid hits.
