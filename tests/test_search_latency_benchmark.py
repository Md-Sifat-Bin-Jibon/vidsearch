import importlib.util
from pathlib import Path

import numpy as np
import pytest

_SCRIPT = Path(__file__).resolve().parent.parent / "benchmarks" / "search_latency.py"
_spec = importlib.util.spec_from_file_location("search_latency", _SCRIPT)
bench = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bench)


def test_random_unit_vectors_are_normalized_float32():
    v = bench.random_unit_vectors(250, 16, np.random.default_rng(0), chunk=100)
    assert v.shape == (250, 16) and v.dtype == np.float32
    assert np.allclose(np.linalg.norm(v, axis=1), 1.0, atol=1e-5)


def test_run_reports_one_row_per_size_and_skips_unknown_index(capsys):
    rows = bench.run([50, 200], ["numpy", "nope"], dim=8, n_queries=5, k=3, seed=0)
    assert [(r["index"], r["size"]) for r in rows] == [("numpy", 50), ("numpy", 200)]
    assert all(r["build"] >= 0 and 0 <= r["median"] <= r["p95"] for r in rows)
    assert "Skipping nope" in capsys.readouterr().err


def test_main_prints_markdown_table(capsys):
    bench.main(["--sizes", "100", "--indexes", "numpy", "--dim", "8", "--queries", "4", "-k", "2"])
    out = capsys.readouterr().out
    assert out.startswith("| Index | Vectors |")
    assert "| numpy | 100 |" in out


def test_main_rejects_non_positive_arguments():
    with pytest.raises(SystemExit, match="must be positive"):
        bench.main(["--sizes", "0"])
