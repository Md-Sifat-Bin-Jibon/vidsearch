# Troubleshooting

The problems below come up most often. Each entry gives the symptom, the cause and the fix.
Run `vidsearch doctor` first: it shows your Python, torch, CUDA/MPS, ffmpeg and installed extras in one screen, and is the most useful thing to paste into a bug report.

## `vidsearch: command not found` after `pip install`

**Symptom.** `pip install` succeeds, but the shell says `vidsearch: command not found` (Windows: `'vidsearch' is not recognized as an internal or external command`).

**Cause.** pip put the `vidsearch` launcher in a scripts folder that is not on your `PATH`. This is common with `pip install --user` (on Windows the folder is `%APPDATA%\Python\Python3XX\Scripts`, on macOS/Linux `~/.local/bin`), and pip prints a warning naming that folder during the install.

**Fix.** Run it through Python instead, which always works:

```bash
python -m vidsearch search "dog"
```

Or add the folder from pip's warning to your `PATH` and open a new terminal. Installing inside a virtual environment (see [Getting started](index.md)) avoids the problem, because activating the environment puts its scripts on `PATH`.

## `ModuleNotFoundError: No module named 'transformers'`

**Symptom.** Indexing or searching stops with `ModuleNotFoundError: No module named 'transformers'` (or `sentencepiece`) while the model loads.

**Cause.** The SigLIP tokenizer needs `transformers`, `sentencepiece` and `protobuf`. They are regular dependencies of VidSearch, so this means they did not reach the Python that runs `vidsearch`: usually the package was installed with `--no-deps`, or into a different environment than the one on your `PATH`.

**Fix.** Install them with the same interpreter that runs VidSearch:

```bash
python -m pip install transformers sentencepiece protobuf
python -m vidsearch search "dog"
```

`python -m pip show vidsearch` tells you whether VidSearch is installed in that interpreter at all.

## PyAV and faster-whisper version clash

**Symptom.** `pip install "vidsearch[speech,pyav]"` reports a dependency conflict on `av`, or speech indexing fails with a `TypeError` from inside PyAV or faster-whisper's audio decoding.

**Cause.** Older faster-whisper releases pin an older PyAV, while the `pyav` extra needs `av>=13`. VidSearch decodes audio with PyAV itself, so it works with any recent pair, but an old faster-whisper drags PyAV backwards.

**Fix.** Upgrade both together:

```bash
python -m pip install -U faster-whisper "av>=13"
```

## CUDA is available but indexing still runs on the CPU

**Symptom.** You have an NVIDIA GPU, yet indexing is as slow as on a laptop CPU and the GPU sits idle.

**Cause.** One of these:

- **CPU-only torch.** The default `pip install torch` on Windows, and the [Docker image](https://github.com/Md-Sifat-Bin-Jibon/vidsearch#docker-cpu), are CPU builds. `vidsearch doctor` then shows CUDA as unavailable.
- **A pinned device.** `--device cpu` (for example in a saved script or shell alias) overrides auto-detection.
- **Apple silicon.** Auto-detection picks CUDA or CPU, never MPS. Pass `--device mps` to use the Apple GPU.
- **OCR.** EasyOCR always runs on the CPU in VidSearch, so `--ocr` indexing stays CPU-bound even when the encoder uses the GPU.

**Fix.** Install a CUDA build of torch from the selector at [pytorch.org](https://pytorch.org/get-started/locally/), check `vidsearch doctor` reports CUDA, and remove any `--device cpu` setting. Then pin it explicitly if you like:

```bash
vidsearch index ./videos --device cuda
```

## Models download again on every run

**Symptom.** Each run starts with a fresh multi-hundred-MB download of the SigLIP (or Whisper / EasyOCR) model.

**Cause.** The model cache lives somewhere that does not survive between runs: inside a Docker container without a volume, on a temporary Colab/CI disk, or under a `HF_HOME` / `HF_HUB_CACHE` that differs between shells.

**Fix.** Point every model at one folder that persists, with `--cache-dir` or the `VIDSEARCH_CACHE` environment variable:

```bash
export VIDSEARCH_CACHE=~/vidsearch-models    # PowerShell: $env:VIDSEARCH_CACHE = "$HOME\vidsearch-models"
vidsearch index ./videos
```

In Docker, mount that folder as a volume too:

```bash
docker run --rm -v "$PWD/videos:/videos" -v "$PWD/index:/index" -v "$PWD/models:/models" \
  -e VIDSEARCH_CACHE=/models vidsearch index /videos -o /index
```

## OCR finds nothing on dark or low-contrast video

**Symptom.** `--ocr` indexing completes, but `--mode text` searches for words you can clearly see on screen return no matches.

**Cause.** EasyOCR drops text it reads with less than 40% confidence, and dim, low-contrast or small text often falls below that. OCR also runs on one frame every 2 seconds (`--ocr-every`), so a caption shown for a moment can be missed, and text in a language not listed in `--ocr-langs` is not recognised.

**Fix.** Sample more often and list every language on screen:

```bash
vidsearch index ./videos --ocr --ocr-every 0.5 --ocr-langs en,bn
```

For very dark footage, brighten a copy with FFmpeg and index that:

```bash
ffmpeg -i dark.mp4 -vf "eq=brightness=0.15:contrast=1.4" bright.mp4
```

From Python you can also lower the confidence cut-off: `VidSearch(ocr="easyocr", ocr_kw={"languages": ["en"], "min_conf": 0.2})`.

## An index fails to load: "written by a newer vidsearch"

**Symptom.** `vidsearch search` or `vidsearch info` stops with:

```text
Index at '.vidsearch' was written by a newer vidsearch (format version 2, this build supports 1). Upgrade vidsearch to load it.
```

**Cause.** The index was built by a newer VidSearch release (on another machine, or before you switched environments) that saves a format this version cannot read.

**Fix.** Upgrade VidSearch in the environment that searches, or rebuild the index with the version you have:

```bash
python -m pip install -U git+https://github.com/Md-Sifat-Bin-Jibon/vidsearch
```

A different message, `Index at '...' is corrupted or incomplete`, means files in the index folder are missing or damaged (often an interrupted indexing run). Re-run `vidsearch index` into that folder.
