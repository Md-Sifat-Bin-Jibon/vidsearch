# Benchmarks

## Search latency

`benchmarks/search_latency.py` builds each index backend from random L2-normalized float32 vectors and times
single-query searches. No model or video is needed. Install the extras for the backends you want to compare, then run
it from a checkout of the repository:

```sh
python -m pip install -e ".[faiss,chroma]"
python benchmarks/search_latency.py
```

By default it measures 10k, 100k and 1M vectors of dimension 768 (the size of the default SigLIP embeddings) with
`numpy`, `faiss` and `chroma`, running 100 timed queries with `k=10` after a short warm-up. Use `--sizes`, `--indexes`,
`--dim`, `--queries` and `-k` to change this. Backends whose extra is not installed are skipped. At 1M vectors each
backend needs about 3 GB of RAM for the vectors alone.

"Build" is the time `Index.add` takes for all vectors. "Search" is the wall-clock time of one `Index.search` call.

### Results

Measured on a free Google Colab CPU runtime (2 vCPUs, 12.7 GB RAM, Linux, Python 3.13) with numpy 2.4.6,
faiss-cpu 1.16.1 and chromadb 1.5.9, using the default settings:

| Index | Vectors | Build (s) | Median search (ms) | p95 search (ms) |
|---|---:|---:|---:|---:|
| numpy | 10,000 | 0.00 | 2.08 | 2.43 |
| faiss | 10,000 | 0.03 | 3.76 | 14.02 |
| chroma | 10,000 | 14.80 | 4.22 | 4.67 |
| numpy | 100,000 | 0.00 | 31.40 | 56.01 |
| faiss | 100,000 | 0.28 | 43.34 | 69.01 |
| chroma | 100,000 | 240.36 | 12.15 | 13.27 |
| numpy | 1,000,000 | 0.01 | 331.60 | 473.21 |
| faiss | 1,000,000 | 2.39 | 444.06 | 622.00 |
| chroma | 1,000,000 | 2782.32 | 83.59 | 153.67 |

How to read these numbers:

- `numpy` and `faiss` (a flat `IndexFlatIP`) are exact: they compare the query with every vector, so search time grows
  linearly with the index. On this 2-core machine faiss is not faster than numpy for one query at a time.
- `chroma` uses an approximate HNSW graph. Searches are several times faster at 100k and 1M vectors, but results can
  differ slightly from the exact top-k, and building the graph is much slower (about 46 minutes for 1M vectors here).
- `numpy` build time is near zero because `add` keeps a reference to the input array instead of copying it.
- For a typical library of a few hours of video indexed at 1 frame per second (around 10k–50k frames), every backend
  answers a query in well under 50 ms. Numbers vary with hardware, so run the script on your own machine to compare.

## Indexing speed (CPU vs GPU)

`benchmarks/bench.py` indexes a synthetic sample video (generated with OpenCV into a temp dir, nothing is
committed) through the real VidSearch pipeline once per device and reports frames/sec for the full
`add_video` path: frame extraction, encoding and index insertion. Model-load time is timed separately and
never mixed into the rate. The first run downloads the encoder model from open_clip's releases into the
model cache; set `VIDSEARCH_CACHE` or `--cache-dir` to choose where it lands.

```sh
python benchmarks/bench.py                            # auto: cuda / mps when available, else cpu
python benchmarks/bench.py --device cpu cuda mps      # explicit device list
python benchmarks/bench.py --video clip.mp4 --fps 2   # benchmark a real file instead
```

Devices whose hardware is missing are skipped with a note, the same way `search_latency.py` skips missing
extras. `--duration`, `--size`, `--fps`, `--batch-size`, `--encoder`, `--model` and `--pretrained` tune the
run; pass `--device cuda` on any CUDA machine to produce the GPU row.

### Results

Measured with the default settings (60 s sample, 640x360, 1 frame/s sampling, batch 32) on a 2-vCPU Intel
Xeon container (Python 3.12, torch 2.15.0+cpu, open_clip 4.3.0, OpenCV 4.13.0):

| Device | Encoder | Frames | Model load (s) | Indexing (s) | Frames/sec |
|---|---|---:|---:|---:|---:|
| cpu | siglip | 60 | 22.8 | 12.8 | 4.68 |

How to read these numbers:

- The frames/sec column covers indexing only: a fresh model load takes about 20 s from cache and is listed
  separately, so re-running `vidsearch index` in the same session does not pay it again.
- At this rate one hour of video at 1 frame/s takes about 13 minutes to index on 2 CPU cores. A CUDA GPU
  typically speeds up the encoding stage by an order of magnitude, but we publish only measured numbers:
  run `python benchmarks/bench.py --device cuda` on your hardware and the script prints the exact Markdown
  row to put in this table.
- Numbers vary with hardware, disk speed and video resolution, so treat them as an order-of-magnitude guide
  and run the script on your own machine before drawing conclusions.
