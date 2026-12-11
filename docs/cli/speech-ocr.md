# Speech and on-screen text

Both are off by default, and both add a second signal that `vidsearch search` ranks alongside
the visual one.

## Speech

- `--transcribe` requires the `speech` extra. Audio is decoded with PyAV and transcribed with faster-whisper.
- `--whisper-model` picks the model size: `tiny`, `base` (default), `small`, `medium` or `large-v3`.
- `--language` forces the spoken language, e.g. `en` or `bn`. The default auto-detects.

## On-screen text

- `--ocr` requires the `ocr` extra.
- `--ocr-langs` takes comma-separated EasyOCR languages, e.g. `en,bn`.
- `--ocr-every` sets the seconds between OCR'd frames (default 2).
- Words that appear in more than 60% of a video's on-screen text segments are treated as watermarks (channel handles, series titles) and dropped; segments left without any text are removed too.
- Pass `--semantic` to also embed every speech segment with a sentence-embedding model (needs `vidsearch[semantic]`), so a query can match by meaning rather than exact words - e.g. 'money' finds 'nine billion dollars'. Segments are embedded once at index time; the model name is stored in the index and the embedder is downloaded lazily on first semantic search.
