"""REST API over a saved index, started with `vidsearch serve`. Install: pip install "vidsearch[serve]"."""
import io
from importlib.util import find_spec
from typing import List, Literal, Optional

from .core import VidSearch

MAX_IMAGE_BYTES = 10 * 1024 * 1024


def _require_serve_deps() -> None:
    """Exit with an install hint unless FastAPI, uvicorn and the upload parser FastAPI needs are installed."""
    multipart = find_spec("python_multipart") or find_spec("multipart")
    if not (find_spec("fastapi") and find_spec("uvicorn") and multipart):
        raise SystemExit('The REST API needs FastAPI and uvicorn: pip install "vidsearch[serve]"')


def create_app(vs: VidSearch):
    """Return a FastAPI app with `GET /search` and `POST /search/image` backed by the loaded index `vs`."""
    _require_serve_deps()
    from fastapi import FastAPI, File, HTTPException, Query, UploadFile
    from PIL import Image

    app = FastAPI(title="VidSearch", description="Search inside videos with natural language.")

    @app.get("/search")
    def search(
        q: str = Query(..., min_length=1, description="What to look for, in plain language."),
        k: int = Query(5, ge=1, le=100, description="Number of results."),
        mode: Literal["auto", "visual", "speech", "text", "hybrid"] = Query("auto"),
        video: Optional[List[str]] = Query(None, description="Only search videos matching this name or glob."),
    ) -> dict:
        """Find the moments that best match a text query."""
        try:
            return {"query": q, "results": vs.search(q, k, mode=mode, videos=video)}
        except (SystemExit, ValueError) as e:  # e.g. mode=speech on an index without a transcript
            raise HTTPException(status_code=400, detail=str(e)) from e

    @app.post("/search/image")
    def search_image(
        file: UploadFile = File(..., description="Image to search with."),
        k: int = Query(5, ge=1, le=100, description="Number of results."),
        video: Optional[List[str]] = Query(None, description="Only search videos matching this name or glob."),
    ) -> dict:
        """Find the moments that look most like an uploaded image."""
        data = file.file.read(MAX_IMAGE_BYTES + 1)
        if len(data) > MAX_IMAGE_BYTES:
            raise HTTPException(status_code=413, detail=f"Image is larger than {MAX_IMAGE_BYTES // 1024 ** 2} MB.")
        try:
            # PIL opens file objects as well as paths, so the upload never touches the disk.
            return {"results": vs.search_image(io.BytesIO(data), k, videos=video)}
        except (SystemExit, OSError, Image.DecompressionBombError) as e:
            raise HTTPException(status_code=400, detail="The upload is not a readable image.") from e

    return app


def serve(db: str, host: str = "127.0.0.1", port: int = 8000) -> None:
    """Load the index at `db` and serve it over HTTP until interrupted."""
    _require_serve_deps()
    import uvicorn

    uvicorn.run(create_app(VidSearch.load(db)), host=host, port=port)
