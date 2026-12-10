# Cookbook

Short, copy-pasteable recipes for everyday VidSearch tasks. Every recipe uses only the documented [command-line reference](cli/index.md) and [Python API](api.md) surface, and works offline once the encoder model has been cached by a first run.

## Index a folder of videos

```sh
vidsearch index ~/Videos/lectures -o .lectures --fps 1
```

- Point `index` at a directory: every `.mp4`, `.mkv`, `.mov`, `.webm`, `.avi`, `.m4v`, `.flv`, `.wmv`, `.mpg`, `.mpeg` or `.ts` file in it (and its subfolders) is indexed.
- `-o` chooses where the index is written; the default is `.vidsearch`.
- `--fps 1` samples one frame per second (the default). Raise it for dense screen recordings, lower it for long talks.
- A file that cannot be indexed is reported on stderr and skipped; everything else is still saved.

Tip: build the index once, then reuse it — search commands read the same folder with `--db`.

## Search with filters

```sh
vidsearch search "gradient descent" --db .lectures -k 5
vidsearch search "gradient descent" --db .lectures --video 'lecture0*' -k 3
vidsearch search "gradient descent" --db .lectures --window 10
```

- `--video` limits results to one or more videos by name or glob. Quote the pattern so the shell does not expand it.
- Hits from the same video within 3 seconds of each other are merged into one result (best score wins). `--window SECONDS` widens or narrows that: `--window 0` keeps every hit.
- `-k` caps the number of results; `--mode visual|speech|text|hybrid` picks which indexes are searched (the default `auto` searches speech and on-screen text too when the index has them).

The same filters exist on the Python side:

```python
from vidsearch import VidSearch

vs = VidSearch.load(".lectures", load_encoder=False)  # metadata-only load: no model download
hits = vs.search("gradient descent", k=5, videos=["lecture01.mp4"], window=10.0)
for h in hits:
    print(h["time"], h["video"], h["score"], h.get("text", ""))
```

Each hit is a dict with `score`, `video`, `t` (seconds), `time` (formatted), and `source` (`visual`, `speech`, or `text`); speech and on-screen-text hits also carry their `text`.

## Search with an image instead of text

```sh
vidsearch search --image slide.png --db .lectures -k 3
```

The image is embedded with the same encoder, so results are visually similar moments. This pairs well with screenshots: index a screencast, then drop in a screenshot of what you remember to find the timestamp. Pass `--json` to get machine-readable output, e.g. to feed into a script.

## Combine speech and on-screen text

Index with the speech and OCR extras enabled:

```sh
python -m pip install -e ".[speech,ocr]"   # from a checkout of this repository
vidsearch index ~/Videos/lectures -o .lectures --transcribe --ocr --ocr-langs en,bn
```

Then search each source on its own or together:

```sh
vidsearch search "null hypothesis" --db .lectures --mode speech   # spoken words only
vidsearch search "p-value table"  --db .lectures --mode text      # on-screen words only
vidsearch search "regression"     --db .lectures --mode hybrid    # frames + speech + text, best wins
```

- `--transcribe` needs the `speech` extra (Whisper); `--ocr` needs the `ocr` extra (EasyOCR). `--ocr-langs` sets the OCR languages.
- `vidsearch info --db .lectures` shows how many speech and on-screen-text segments were indexed before you search.

The same setup through Python:

```python
from vidsearch import VidSearch

vs = VidSearch(transcriber="whisper", ocr="easyocr", ocr_kw={"languages": ["en", "bn"]}, ocr_every=2.0)
vs.add_path("~/Videos/lectures")
vs.save(".lectures")
```

## Export clips around hits

```sh
vidsearch search "boundary conditions" --db .lectures --export clips/
```

`--export` cuts a short clip (about 3 seconds on each side of the hit) around every result into the given directory using FFmpeg, which must be installed. Combine it with `--json` to also log exactly which moments were exported.

From Python, use the exporter directly on search results:

```python
from vidsearch.export import export_clips

hits = vs.search("boundary conditions", k=3)
print(export_clips(hits, "clips/"))  # list of written file paths
```

## Wrap VidSearch in a tiny web app

A minimal Flask server that answers `/search?q=` with JSON results:

```python
from flask import Flask, abort, jsonify, request
from vidsearch import VidSearch

vs = VidSearch.load(".lectures")  # loads once at startup
app = Flask(__name__)

@app.get("/search")
def search():
    q = request.args.get("q", "").strip()
    if not q:
        abort(400, description="missing ?q=")
    k = min(int(request.args.get("k", 5)), 20)
    return jsonify(hits=vs.search(q, k=k))
```

Run it with `flask --app app run`, then open `http://127.0.0.1:5000/search?q=gradient+descent`. The same shape works with FastAPI:

```python
from fastapi import FastAPI, HTTPException, Query
from vidsearch import VidSearch

vs = VidSearch.load(".lectures")
app = FastAPI()

@app.get("/search")
def search(q: str = Query(min_length=1), k: int = Query(5, le=20)):
    return {"hits": vs.search(q, k=k)}
```

Run it with `uvicorn app:app` and call `/search?q=gradient+descent`. VidSearch is a plain Python object, so one index can back any number of request handlers; keep the `VidSearch.load` call at import time so the model loads once, not per request.

## See also

- [Getting started](index.md) — installation and a first index/search loop
- [Command-line reference](cli/index.md) — every flag in detail
- [Python API](api.md) — the full `VidSearch` class
- [FAQ](faq.md) — GPU support, model size, offline use and privacy
