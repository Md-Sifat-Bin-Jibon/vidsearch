# Speech and on-screen text

Both are off by default, and both add a second signal that `vidsearch search` ranks alongside
the visual one.

## Speech

- `--transcribe` requires the `speech` extra. Audio is decoded with PyAV and transcribed with faster-whisper.
- `--whisper-model` picks the model size: `tiny`, `base` (default), `small`, `medium` or `large-v3`.
- `--language` forces the spoken language, e.g. `en` or `bn`. The default auto-detects.

## Speaker diarization

- `--diarize` (needs `--transcribe` and the `diarize` extra) tags every speech segment with who is
  speaking: the pyannote speaker-diarization pipeline runs over the same decoded audio, and each
  transcript segment gets the label of the turn it overlaps most (`SPEAKER_00`, `SPEAKER_01`, ...).
- The pyannote models are gated on Hugging Face: accept the terms on the model page once, then run
  `huggingface-cli login` or set the `HF_TOKEN` environment variable. vidsearch never stores your token.
- If diarization fails (missing extra, no token, model error), indexing continues with untagged
  segments - you lose the speaker tags, not the transcript.
- On the search side, `--speaker SPEAKER_00` restricts results to one speaker; the label also shows
  up in the table output and in `--json`.

## On-screen text

- `--ocr` requires the `ocr` extra.
- `--ocr-langs` takes comma-separated EasyOCR languages, e.g. `en,bn`.
- `--ocr-every` sets the seconds between OCR'd frames (default 2).
- Words that appear in more than 60% of a video's on-screen text segments are treated as watermarks (channel handles, series titles) and dropped; segments left without any text are removed too.
