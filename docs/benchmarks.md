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
