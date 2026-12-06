"""Gradio demo for VidSearch: upload a video, search it in plain English, click a hit to jump the player."""

import hashlib
import html
import json
import os
import tempfile
import urllib.request
from typing import Any, List, Optional, Tuple
from urllib.parse import quote

os.environ.setdefault("GRADIO_TEMP_DIR", os.path.join(tempfile.gettempdir(), "vidsearch-gradio"))
os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
os.environ.setdefault("HF_HUB_VERBOSITY", "error")

import gradio as gr  # noqa: E402

from vidsearch import VidSearch  # noqa: E402

UPLOAD_DIR = os.environ["GRADIO_TEMP_DIR"]
SAMPLE_URL = "https://mdn.github.io/shared-assets/videos/flower.mp4"
SAMPLE_SHA256 = "0cd83d944a6ca7822b4a8306cecc60a36e859b041f6702c6a1ad9ead78924451"

# Runs once on page load (Gradio 6 moved js= from Blocks to launch). Result rows
# call seekTo() from inline onclick; <script> tags inside gr.HTML never execute.
SEEK_JS = """
window.seekTo = function (t, src) {
  var v = document.getElementById("vs-player");
  if (!v || v.tagName !== "VIDEO") return;
  if (src && v.getAttribute("src") !== src) {
    v.setAttribute("src", src);
    v.load();
    v.addEventListener("loadedmetadata", function once() {
      v.removeEventListener("loadedmetadata", once);
      v.currentTime = t;
      v.play().catch(function () {});
    });
  } else {
    v.currentTime = t;
    v.play().catch(function () {});
  }
};
"""

_ENGINE: Optional[VidSearch] = None
_INDEXED_PATHS: set = set()


def file_url(path: str) -> str:
    """URL Gradio serves a local file under."""
    return f"/gradio_api/file={quote(path, safe='/')}"


def build_player_html(path: Optional[str] = None) -> str:
    """Player markup; seekTo() itself lives in SEEK_JS."""
    if not path:
        return (
            '<div id="vs-player" style="width:100%;min-height:220px;display:flex;align-items:center;'
            "justify-content:center;border-radius:12px;background:rgba(127,127,127,0.12);"
            'color:rgba(127,127,127,0.95);text-align:center;padding:24px;">'
            "Index a video, then click a result to play it here.</div>"
        )
    src = html.escape(file_url(path), quote=True)
    return (
        f'<video id="vs-player" controls preload="metadata" src="{src}" '
        'style="width:100%;max-height:440px;border-radius:12px;background:#000;display:block;"></video>'
    )


def filter_hits(hits: List[dict]) -> List[dict]:
    """Drop hits whose video file no longer exists on disk."""
    return [h for h in hits if os.path.exists(h["video"])]


def build_results_html(hits: List[dict]) -> str:
    """Clickable result rows; each row seeks the player via inline onclick."""
    top = max((h["score"] for h in hits), default=0.0)
    rows = []
    for h in hits:
        frac = (max(h["score"], 0.0) / top) if top > 0 else 1.0
        pct = min(100, round(frac * 100))
        name = html.escape(os.path.basename(h["video"]))
        t = float(h["t"])
        js = html.escape(f"seekTo({t!r},{json.dumps(h['video'])})", quote=True)
        rows.append(
            f'<div role="button" title="Play from {t:g}s" onclick="{js}" '
            'style="display:flex;gap:10px;align-items:center;padding:8px 10px;border-radius:8px;'
            'cursor:pointer;background:rgba(127,127,127,0.08);">'
            f'<span style="font-family:monospace;min-width:60px;">{html.escape(str(h["time"]))}</span>'
            '<div style="flex:1;height:8px;border-radius:4px;background:rgba(127,127,127,0.25);overflow:hidden;">'
            f'<div style="width:{pct}%;height:100%;background:#4ade80;"></div></div>'
            f'<span style="font-family:monospace;min-width:52px;text-align:right;">{h["score"]}</span>'
            f'<span style="min-width:0;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;">{name}</span>'
            "</div>"
        )
    return f'<div style="display:flex;flex-direction:column;gap:6px;">{"".join(rows)}</div>'


def get_engine() -> VidSearch:
    """Build the shared engine once; first call downloads SigLIP (~350 MB)."""
    global _ENGINE
    if _ENGINE is None:
        _ENGINE = VidSearch()
    return _ENGINE


def index_video(path: Optional[str]) -> Tuple[str, Any]:
    """Index one uploaded video; returns (status markdown, player html)."""
    if not path:
        return "Upload a video first.", gr.skip()
    if path in _INDEXED_PATHS:
        return "Already indexed this video.", gr.skip()
    if _ENGINE is None:
        gr.Info("First run: loading SigLIP (~350 MB download), may take a minute...")
    try:
        n = get_engine().add_video(path, verbose=False)
    except SystemExit as e:
        return f"Indexing failed: {e}", gr.skip()
    except Exception as e:
        return f"Indexing failed: {e}", gr.skip()
    _INDEXED_PATHS.add(path)
    name = html.escape(os.path.basename(path))
    return f"Indexed **{n}** frames from `{name}`", build_player_html(path)


def index_sample() -> Tuple[str, Any]:
    """Download the tutorial's 5 s flower clip and index it."""
    os.makedirs(UPLOAD_DIR, exist_ok=True)
    dest = os.path.join(UPLOAD_DIR, "sample_flower.mp4")
    if not os.path.exists(dest):
        try:
            urllib.request.urlretrieve(SAMPLE_URL, dest)
        except Exception as e:
            return f"Could not download sample: {e}", gr.skip()
        with open(dest, "rb") as f:
            digest = hashlib.sha256(f.read()).hexdigest()
        if digest != SAMPLE_SHA256:
            os.remove(dest)
            return "Sample download corrupted (sha256 mismatch).", gr.skip()
    return index_video(dest)


def search(query: str) -> str:
    """Query the shared index; returns results HTML or a plain-text message."""
    query = (query or "").strip()
    if not query:
        return "Type a query first."
    if _ENGINE is None or not _INDEXED_PATHS:
        return "Index a video first."
    try:
        hits = filter_hits(_ENGINE.search(query, k=5))
    except Exception as e:
        return f"Search failed: {e}"
    if not hits:
        return "No matches."
    return build_results_html(hits)


def build_ui() -> gr.Blocks:
    with gr.Blocks(title="VidSearch") as demo:
        gr.Markdown(
            "# VidSearch\nSearch inside videos with plain English — upload, index, "
            "then click a result to jump the player to that moment."
        )
        with gr.Row():
            with gr.Column(scale=1):
                video = gr.Video(label="Upload a video", sources=["upload"], height=240)
                btn_index = gr.Button("Index video", variant="primary")
                idx_status = gr.Markdown("*No video indexed yet.*")
                btn_sample = gr.Button("Try sample video (5 s flower clip)")
                query = gr.Textbox(
                    label="Describe a moment",
                    placeholder="e.g. a person walking a dog",
                )
                btn_search = gr.Button("Search", variant="primary")
            with gr.Column(scale=2):
                player = gr.HTML(build_player_html())
                results = gr.HTML("Results appear here.")
        btn_index.click(index_video, inputs=[video], outputs=[idx_status, player])
        btn_sample.click(index_sample, outputs=[idx_status, player])
        query.submit(search, inputs=[query], outputs=[results])
        btn_search.click(search, inputs=[query], outputs=[results])
    return demo


demo = build_ui()

if __name__ == "__main__":
    os.makedirs(UPLOAD_DIR, exist_ok=True)
    demo.launch(allowed_paths=[UPLOAD_DIR], js=SEEK_JS)
