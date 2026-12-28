# Speech and on-screen text

Speech and on-screen text can be searched alongside the visual index. Whisper and OCR are opt-in.

## Speech

`vidsearch index` and `vidsearch watch` default to `--subtitles auto`. For a local `lecture.mp4`,
they look for UTF-8 `lecture.srt`, then `lecture.vtt`. Indexing those cues requires no speech model.
If neither file exists, indexing continues without speech. Use `--subtitles off` to ignore both files.

```bash
vidsearch index ./lectures
vidsearch search "photosynthesis" --mode speech
vidsearch info
```

`info` shows the speech source for each video with indexed cues. A subtitle-only edit does not
change the video's size or modification time. Run a full index without `--incremental` or `--resume`
to pick up such edits.

- `--transcribe` takes priority over subtitles. It requires the `speech` extra and uses PyAV and faster-whisper.
- `--whisper-model` picks the model size: `tiny`, `base` (default), `small`, `medium` or `large-v3`.
- `--language` forces the spoken language, e.g. `en` or `bn`. The default auto-detects.

## On-screen text

- `--ocr` requires the `ocr` extra.
- `--ocr-langs` takes comma-separated EasyOCR languages, e.g. `en,bn`.
- `--ocr-every` sets the seconds between OCR'd frames (default 2).
- Words that appear in more than 60% of a video's on-screen text segments are treated as watermarks (channel handles, series titles) and dropped; segments left without any text are removed too.
