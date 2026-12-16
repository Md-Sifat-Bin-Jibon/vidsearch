# Getting started

VidSearch indexes frames from local videos and finds matching moments from a natural-language query. Install it in a virtual environment with Python 3.9 or later:

```sh
python -m venv .venv
# macOS/Linux:
. .venv/bin/activate
# On Windows, use .venv\Scripts\activate instead.
python -m pip install -e .
```

Run those commands from a checkout of this repository. Create an index from a single video or a folder, then query that index:

```sh
vidsearch index lectures -o .lectures-index --fps 1
vidsearch search "a diagram of a graph" --db .lectures-index --mode visual -k 3
```

The default visual encoder is SigLIP, and the first model-backed run can download its weights. The default NumPy index needs no optional index package. Use the same index path for indexing and searching. For help about index formats, speech, OCR and clip export, see the [command-line reference](cli/index.md). To work in a script instead, see the [Python API](api.md). If something goes wrong, see [Troubleshooting](troubleshooting.md).
