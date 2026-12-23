# FAQ

## Does it use my GPU?

Yes, automatically. Torch detects CUDA and the SigLIP encoder runs on the GPU when one is available, otherwise it falls back to CPU. Indexing speed scales with your device: roughly real-time on a modern GPU and much slower on CPU (a few frames per second). For CPU-only boxes, consider a lower `--fps` (e.g. `0.5`) or a smaller `--model`.

## How big is the model?

The default encoder is SigLIP ViT-B-16, a few hundred MB as a checkpoint. It downloads once from Hugging Face into your local HF cache, then every later run reuses it. A bigger `--model` (e.g. `ViT-SO400M-14-SigLIP-384`) is more accurate but noticeably larger and slower.

## Where are models downloaded?

By default each library uses its own cache (Hugging Face for SigLIP, and so on). Set `VIDSEARCH_CACHE` or pass `--cache-dir` to `index`/`search` to keep every model under one folder instead: SigLIP/MobileCLIP in `open_clip/`, Whisper in `whisper/`, EasyOCR in `easyocr/`.

## Does it work offline?

Yes, after the first model download. Indexing and searching are local operations; the only network access is fetching the model checkpoint (and Whisper/EasyOCR models if you opt into `--transcribe`/`--ocr`), which is cached afterwards. There is no telemetry anywhere in the pipeline.

Add `--offline` to `index` or `search` to guarantee it: VidSearch then sets `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1`, never contacts the network, and stops with a clear message if a model is not in the cache yet (run the command once online to download it).

## Do my videos leave my machine?

No. Frames, transcripts, and the index itself never leave your machine — there is no upload step and no cloud service. The saved index is plain `.npy` + JSON files (or a local Chroma/Faiss store) in the folder you choose (default `.vidsearch`).

## Where should I put the index? Can I move it?

Keep it in a folder you control (`-o /some/path`). The index is portable between machines with the same OS you built it on — copy the folder and point `--db` at it, or open it with `VidSearch.load(path)` in Python. In Docker, mount it as a volume so it survives between runs.

## Why are my scores so low?

SigLIP image-text cosine similarity lives on a small scale: roughly 0.10–0.30 is a confident match and unrelated frames sit near 0.00–0.05. Compare the top hits against each other rather than expecting 0.9+ scores. If everything looks weak, try rephrasing the query, raising `--fps`, or a bigger `--model`.
