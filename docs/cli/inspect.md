# Inspect and diagnose

## Inspect an index

```text
vidsearch info [--db INDEX]
```

- Prints the encoder, index backend, extractor and fps, frame and video counts, speech and on-screen text segment counts, size on disk, and a per-video frame table with the covered time span.
- It reads only metadata (`config.json`, vector metas, transcripts), so it never downloads or runs the encoder model.

## Check your environment

```text
vidsearch doctor
```

- Prints the VidSearch, Python and platform versions, the installed torch version, whether CUDA or MPS is available, whether `ffmpeg` is on your `PATH`, which optional extras are installed (with the `pip install` command for every missing one) and the size of your model cache. Paste it into bug reports.
- It never downloads a model or opens an index, and it always exits with status 0: it reports problems instead of failing on them.
- The model cache is the shared Hugging Face folder (`HF_HUB_CACHE`, else `HF_HOME/hub`, else `~/.cache/huggingface/hub`), so its size includes models used by other tools too.
