# Inspect and diagnose

## Inspect an index

```text
vidsearch info [--db INDEX]
```

- Prints the encoder, index backend, extractor and fps, frame and video counts, speech and on-screen text segment counts, size on disk, and a per-video frame table with the covered time span.
- It reads only metadata (`config.json`, vector metas, transcripts), so it never downloads or runs the encoder model.

## Remove a video from an index

```text
vidsearch remove VIDEO [--db INDEX]
```

- Drops every frame, speech segment and on-screen text segment of one video, then saves the index in place.
- `VIDEO` may be the exact path used at index time or an unambiguous suffix of it (`lecture1.mp4` matches `/data/lectures/lecture1.mp4`).
- A suffix that matches several videos is rejected with their full paths; remove one by full path.
- Removing the last video that had speech or on-screen text also deletes the now-stale `transcript.json` / `screen_text.json`.

## Check your environment

```text
vidsearch doctor
```

- Prints the VidSearch, Python and platform versions, the installed torch version, whether CUDA or MPS is available, whether `ffmpeg` is on your `PATH`, which optional extras are installed (with the `pip install` command for every missing one) and the size of your model cache. Paste it into bug reports.
- It never downloads a model or opens an index, and it always exits with status 0: it reports problems instead of failing on them.
- The model cache is the shared Hugging Face folder (`HF_HUB_CACHE`, else `HF_HOME/hub`, else `~/.cache/huggingface/hub`), so its size includes models used by other tools too.
