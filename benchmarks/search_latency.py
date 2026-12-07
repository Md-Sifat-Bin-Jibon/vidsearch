"""Measure search latency of the vector index backends on synthetic data.

Builds an index of random L2-normalized float32 vectors for each size and backend,
then times single-query searches. No model or video is needed.

    python benchmarks/search_latency.py
    python benchmarks/search_latency.py --sizes 10000 100000 --indexes numpy faiss --queries 200

Backends whose optional dependency is missing (``vidsearch[faiss]``, ``vidsearch[chroma]``)
are skipped with a note. 1M vectors of dim 768 take about 3 GB of RAM per backend.
"""
import argparse
import statistics
import sys
import time
from typing import Dict, List, Optional, Sequence

import numpy as np

import vidsearch.indexes  # noqa: F401  (registers the index backends)
from vidsearch import registry

DEFAULT_SIZES = [10_000, 100_000, 1_000_000]
DEFAULT_INDEXES = ["numpy", "faiss", "chroma"]
WARMUP_QUERIES = 3


def random_unit_vectors(n: int, dim: int, rng: np.random.Generator, chunk: int = 100_000) -> np.ndarray:
    """Return an (n, dim) float32 array of random L2-normalized vectors, generated in chunks to bound memory."""
    out = np.empty((n, dim), dtype="float32")
    for start in range(0, n, chunk):
        block = rng.standard_normal((min(chunk, n - start), dim), dtype=np.float32)
        block /= np.linalg.norm(block, axis=1, keepdims=True)
        out[start:start + len(block)] = block
    return out


def bench_index(name: str, vectors: np.ndarray, queries: np.ndarray, k: int) -> Dict[str, float]:
    """Build one index from ``vectors`` and time a search for each query. Times are in seconds."""
    index = registry.get(registry.INDEXES, name)
    metas = [{"video": "synthetic.mp4", "t": float(i)} for i in range(len(vectors))]
    start = time.perf_counter()
    index.add(vectors, metas)
    build = time.perf_counter() - start

    for q in queries[:WARMUP_QUERIES]:
        index.search(q, k)
    latencies = []
    for q in queries:
        start = time.perf_counter()
        index.search(q, k)
        latencies.append(time.perf_counter() - start)
    latencies.sort()
    p95 = latencies[min(len(latencies) - 1, int(round(0.95 * (len(latencies) - 1))))]
    return {"build": build, "median": statistics.median(latencies), "p95": p95}


def run(sizes: Sequence[int], indexes: Sequence[str], dim: int, n_queries: int, k: int, seed: int) -> List[dict]:
    """Benchmark every (size, backend) pair and return one result row per pair."""
    rng = np.random.default_rng(seed)
    queries = random_unit_vectors(n_queries, dim, rng)
    available = []
    for name in indexes:
        try:
            registry.get(registry.INDEXES, name)
        except (ImportError, SystemExit, KeyError) as e:
            print(f"Skipping {name}: {e}", file=sys.stderr)
            continue
        available.append(name)

    rows = []
    for n in sizes:
        vectors = random_unit_vectors(n, dim, rng)
        for name in available:
            print(f"{name}: {n:,} vectors ...", end=" ", file=sys.stderr, flush=True)
            row = {"index": name, "size": n, **bench_index(name, vectors, queries, k)}
            print(f"median {row['median'] * 1000:.2f} ms", file=sys.stderr, flush=True)
            rows.append(row)
        del vectors
    return rows


def format_table(rows: List[dict]) -> str:
    """Render result rows as a Markdown table, latencies in milliseconds."""
    lines = [
        "| Index | Vectors | Build (s) | Median search (ms) | p95 search (ms) |",
        "|---|---:|---:|---:|---:|",
    ]
    for r in rows:
        lines.append(
            f"| {r['index']} | {r['size']:,} | {r['build']:.2f} | {r['median'] * 1000:.2f} | {r['p95'] * 1000:.2f} |"
        )
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> None:
    """Parse arguments, run the benchmark and print a Markdown table."""
    p = argparse.ArgumentParser(description="Search latency of vidsearch index backends on random vectors.")
    p.add_argument("--sizes", type=int, nargs="+", default=DEFAULT_SIZES, help="index sizes (number of vectors)")
    p.add_argument("--indexes", nargs="+", default=DEFAULT_INDEXES, help="backends to compare")
    p.add_argument("--dim", type=int, default=768, help="vector dimension (768 matches the default SigLIP model)")
    p.add_argument("--queries", type=int, default=100, help="timed queries per index")
    p.add_argument("-k", type=int, default=10, help="results per query")
    p.add_argument("--seed", type=int, default=0, help="random seed")
    args = p.parse_args(argv)
    if min(args.sizes) < 1 or args.queries < 1 or args.k < 1 or args.dim < 1:
        raise SystemExit("--sizes, --queries, -k and --dim must be positive")
    print(format_table(run(args.sizes, args.indexes, args.dim, args.queries, args.k, args.seed)))


if __name__ == "__main__":
    main()
