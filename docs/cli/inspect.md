# Inspect and diagnose

## Inspect an index

```text
vidsearch info [--db INDEX]
```

- Prints the encoder, index backend, extractor and fps, frame and video counts, speech and on-screen text segment counts, size on disk, and a per-video frame table with the covered time span.
- With a chapter-capable PyAV installed (`pip install 'vidsearch[pyav]'`), indexing saves container chapters alongside each video. `info` lists their times and titles. Search labels each hit with its chapter (`chapter` in JSON), including the start time and excluding the end time. Re-index older videos to pick up chapters.
- It reads only metadata (`config.json`, vector metas, transcripts), so it never downloads or runs the encoder model.
- Reports differences between recorded batches and the current encoder, model weights, and FPS settings. It also reports incomplete or invalid batch history.

## Check your environment

```text
vidsearch doctor [--json] [--db INDEX]
```

- Prints the VidSearch, Python and platform versions, the installed torch version, whether CUDA or MPS is available, whether `ffmpeg` is on your `PATH`, which optional extras are installed (with the `pip install` command for every missing one) and the size of your model cache. Paste it into bug reports.
- It never downloads a model or opens an index. Both human and JSON modes exit with status 0 for diagnostic findings; argparse usage errors still exit with status 2.
- Output must be writable: a closed stdout or a broken output pipe is outside this diagnostic contract.
- The model cache is resolved in this order: `VIDSEARCH_CACHE` (its `open_clip` subfolder), else `HF_HUB_CACHE`, else `HF_HOME/hub`, else `XDG_CACHE_HOME/huggingface/hub`, else `~/.cache/huggingface/hub`. Its size includes models used by other tools too.
- `--json` prints one machine-readable object to stdout and nothing else. Without it, the human report is unchanged.
- Also checks the selected index's `config.json` for batch settings that differ (encoder or FPS). Without `--db`, it checks `.vidsearch` when present. It never loads vectors, and still exits with status 0 when it reports a difference.
- Index-settings findings are printed by the human report only; the `--json` object stays on schema v1.

### Machine-readable output (schema v1)

`vidsearch doctor --json` and `python -m vidsearch doctor --json` emit a single JSON object:

| Field | Type | Meaning |
|---|---|---|
| `schema_version` | integer | Contract version; currently `1`. |
| `versions.vidsearch` | string | Installed VidSearch version. |
| `versions.python` | string | Python interpreter version. |
| `versions.torch` | string or null | Torch version; null when Torch is missing or broken. |
| `versions.cuda_build` | string or null | CUDA version Torch was built with; null when unknown or Torch is missing/broken. |
| `versions.ffmpeg` | string or null | FFmpeg version; null when FFmpeg is absent, cannot be run, or its output cannot be read/parsed. |
| `torch_status` | string | `ok`, `missing`, or `broken`. |
| `devices.cuda` | boolean | Whether Torch reports CUDA as available. |
| `devices.mps` | boolean | Whether Torch reports MPS as available. |
| `devices.cuda_device` | string or null | Name of CUDA device 0; null when CUDA is unavailable. |
| `extras` | object | Boolean per optional extra: `pyav`, `scene`, `faiss`, `chroma`, `speech`, `ocr`, `app`. |
| `cache.bytes` | integer or null | Bytes under the model cache; `null` when the folder does not exist, `0` when it is empty. |

`versions.cuda_build` records what Torch was built for, not whether CUDA works now: a CUDA build on a machine without a usable GPU reports `devices.cuda: false`. A module that cannot be found is `missing`; any error during discovery, import or probing is `broken`. In both cases the device flags are `false`, device/CUDA-version fields are `null`, and the other independent diagnostics are still reported. `extras` reports whether each optional module can be discovered, not whether it imports or runs correctly.

In JSON mode, diagnostic output produced while probing is kept off stdout so the output remains a single parseable object. `--json` does not change the exit code for diagnostic findings.

Example:

```json
{
  "schema_version": 1,
  "versions": {"vidsearch": "0.2.0", "python": "3.12.1", "torch": "2.5.0", "cuda_build": "12.4", "ffmpeg": "7.1"},
  "torch_status": "ok",
  "devices": {"cuda": false, "mps": false, "cuda_device": null},
  "extras": {"pyav": false, "scene": false, "faiss": false, "chroma": false, "speech": false, "ocr": false, "app": false},
  "cache": {"bytes": 0}
}
```

Compatibility: v1 allows new fields and new `extras` keys, so scripts should ignore unknown fields. Removing, renaming or moving existing fields, changing their types, units or null semantics, or changing the allowed `torch_status` enum values, requires a new `schema_version`. Key order and whitespace are not part of the contract.

Script example:

```bash
if python -m vidsearch doctor --json | python -c 'import json, sys; sys.exit(0 if json.load(sys.stdin)["devices"]["cuda"] else 1)'; then
  echo "CUDA is available"
fi
```

## Inspect older indexes

Older indexes still load and search. Incremental updates record settings for new frames. The original encoder and FPS of frames without batch records remain unknown.
