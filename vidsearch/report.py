import base64
import html
import io
import os
from typing import List, Optional

from . import remote


def extract_thumbnail(
    video: str,
    t: float,
    max_width: int = 320,
    max_height: Optional[int] = None,
    quality: int = 85,
) -> Optional[str]:
    """Extract a frame at timestamp `t` (seconds) as a base64 JPEG data URI, or None if unavailable."""
    if not video or remote.is_url(str(video)) or not os.path.isfile(video):
        return None
    import cv2
    from PIL import Image

    cap = None
    try:
        cap = cv2.VideoCapture(video)
        if not cap.isOpened():
            return None
        cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, float(t)) * 1000.0)
        ok, frame = cap.read()
        if not ok or frame is None:
            return None
        img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        img.thumbnail((max_width, max_height or img.height))
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=quality)
    except (cv2.error, OSError):
        return None
    finally:
        if cap is not None:
            cap.release()

    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{encoded}"


def render_html(results: List[dict], query: str = "", max_width: int = 320) -> str:
    """Render search results as a self-contained HTML page with embedded frame thumbnails."""
    escaped_query = html.escape(query, quote=True)
    heading = f"VidSearch — {escaped_query}" if escaped_query else "VidSearch Report"
    subtitle = f"{len(results)} match" + ("" if len(results) == 1 else "es")

    cards = []
    for r in results:
        video = str(r.get("video", ""))
        t = float(r.get("t", 0.0))
        ts = html.escape(str(r.get("time", "")), quote=True)
        score = f"{float(r.get('score', 0.0)):.4f}"
        source = html.escape(str(r.get("source", "visual")), quote=True)
        name = html.escape(os.path.basename(video) or video, quote=True)
        full_path = html.escape(video, quote=True)
        text = r.get("text")

        thumb_uri = extract_thumbnail(video, t, max_width=max_width)
        if thumb_uri:
            media = f'<img class="thumb" src="{thumb_uri}" alt="{name} at {ts}">'
        else:
            media = '<div class="thumb placeholder">Thumbnail unavailable</div>'

        snippet_html = ""
        if text:
            snippet_html = f'<p class="snippet">{html.escape(str(text), quote=True)}</p>'

        cards.append(
            f"""    <article class="card">
      {media}
      <div class="meta">
        <div class="row">
          <span class="time">{ts}</span>
          <span class="badge">{source}</span>
          <span class="score">score {score}</span>
        </div>
        <div class="video" title="{full_path}">{name}</div>
        {snippet_html}
      </div>
    </article>"""
        )

    if cards:
        body_content = '  <section class="grid">\n' + "\n".join(cards) + "\n  </section>"
    else:
        body_content = '  <p class="empty">No matches found.</p>'

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>{heading}</title>
  <style>
    body {{
      font-family: system-ui, -apple-system, sans-serif;
      margin: 0; padding: 24px; background: #f8fafc; color: #0f172a;
    }}
    header {{ max-width: 1100px; margin: 0 auto 24px; }}
    h1 {{ margin: 0 0 4px; font-size: 1.5rem; }}
    .sub {{ margin: 0; color: #64748b; font-size: 0.9rem; }}
    .grid {{
      max-width: 1100px; margin: 0 auto; display: grid;
      grid-template-columns: repeat(auto-fill, minmax(280px, 1fr)); gap: 16px;
    }}
    .card {{
      background: #fff; border: 1px solid #e2e8f0; border-radius: 10px;
      overflow: hidden; box-shadow: 0 1px 2px rgba(0, 0, 0, 0.04);
    }}
    .thumb {{ display: block; width: 100%; aspect-ratio: 16 / 9; object-fit: cover; background: #0f172a; }}
    .placeholder {{ display: flex; align-items: center; justify-content: center; color: #94a3b8; font-size: 0.85rem; }}
    .meta {{ padding: 12px; }}
    .row {{ display: flex; align-items: center; gap: 8px; margin-bottom: 6px; font-size: 0.85rem; }}
    .time {{ font-weight: 700; font-variant-numeric: tabular-nums; }}
    .badge {{ background: #e2e8f0; color: #334155; padding: 2px 6px; border-radius: 999px; font-size: 0.75rem; }}
    .score {{ margin-left: auto; color: #475569; font-variant-numeric: tabular-nums; }}
    .video {{ font-size: 0.85rem; color: #334155; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }}
    .snippet {{ margin: 8px 0 0; font-size: 0.85rem; color: #475569; }}
    .empty {{ max-width: 1100px; margin: 0 auto; color: #64748b; }}
  </style>
</head>
<body>
  <header>
    <h1>{heading}</h1>
    <p class="sub">{subtitle}</p>
  </header>
{body_content}
</body>
</html>
"""


def write_html_report(results: List[dict], out_path: str, query: str = "", max_width: int = 320) -> str:
    """Write an HTML report with thumbnails for `results` to `out_path` and return the path."""
    parent = os.path.dirname(out_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    content = render_html(results, query=query, max_width=max_width)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(content)
    return out_path
