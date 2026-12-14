import base64
import io
import json

import cv2
import numpy as np
from PIL import Image

from vidsearch import cli
from vidsearch.report import extract_thumbnail, render_html, write_html_report


def _make_video(path, width: int = 64, height: int = 48, fps: float = 5.0, frames: int = 10) -> str:
    fourcc = cv2.VideoWriter_fourcc(*"MJPG")
    writer = cv2.VideoWriter(str(path), fourcc, fps, (width, height))
    for i in range(frames):
        frame = np.zeros((height, width, 3), dtype=np.uint8)
        if i < frames // 2:
            frame[:, :] = (0, 0, 255)  # red in BGR
        else:
            frame[:, :] = (255, 0, 0)  # blue in BGR
        writer.write(frame)
    writer.release()
    return str(path)


def test_extract_thumbnail_from_video_and_missing(tmp_path):
    video = _make_video(tmp_path / "sample.avi")
    uri = extract_thumbnail(video, 0.2, max_width=32)
    assert uri is not None and uri.startswith("data:image/jpeg;base64,")

    raw = base64.b64decode(uri.split(",", 1)[1])
    img = Image.open(io.BytesIO(raw))
    assert img.width == 32
    assert img.height == 24

    assert extract_thumbnail(str(tmp_path / "missing.mp4"), 0.0) is None


def test_render_html_includes_metadata_thumbnails_and_escapes(tmp_path):
    video = _make_video(tmp_path / "clip.avi")
    results = [
        {"score": 0.8123, "video": video, "t": 0.2, "time": "0:00", "source": "visual"},
        {
            "score": 0.95,
            "video": str(tmp_path / "missing.mp4"),
            "t": 12.0,
            "time": "0:12",
            "source": "speech",
            "text": "<b>hello</b>",
        },
    ]
    page = render_html(results, query='<script>alert("x")</script>')
    assert "data:image/jpeg;base64," in page
    assert "Thumbnail unavailable" in page
    assert "0:00" in page and "0.8123" in page
    assert "0:12" in page and "0.9500" in page
    assert "clip.avi" in page
    assert "<script>" not in page
    assert "&lt;script&gt;" in page
    assert "&lt;b&gt;hello&lt;/b&gt;" in page


def test_render_html_empty_results():
    page = render_html([], query="nothing")
    assert "No matches found." in page
    assert "0 matches" in page


def test_write_html_report_creates_nested_file(tmp_path):
    out = tmp_path / "nested" / "report.html"
    written = write_html_report([], str(out), query="sunset")
    assert written == str(out)
    assert out.is_file()
    assert "sunset" in out.read_text(encoding="utf-8")


def test_cli_search_html_text_image_and_json(monkeypatch, tmp_path, capsys):
    video = _make_video(tmp_path / "demo.avi")
    query_img = tmp_path / "q.png"
    Image.new("RGB", (8, 8), (255, 0, 0)).save(query_img)

    sample = [{"score": 0.75, "video": video, "t": 0.2, "time": "0:00", "source": "visual"}]

    class Stub:
        def search(self, query, k, mode="auto", videos=None, window=3.0, t_min=None, t_max=None, sort="score"):
            return sample

        def search_image(self, path, k, videos=None, window=3.0, t_min=None, t_max=None, sort="score"):
            return sample

    monkeypatch.setattr(cli.VidSearch, "load", classmethod(lambda cls, db: Stub()))

    text_report = tmp_path / "text_report.html"
    cli.main(["search", "red screen", "--html", str(text_report)])
    out = capsys.readouterr().out
    assert "saved HTML report" in out
    html_text = text_report.read_text(encoding="utf-8")
    assert "red screen" in html_text and "data:image/jpeg;base64," in html_text

    img_report = tmp_path / "img_report.html"
    cli.main(["search", "--image", str(query_img), "--html", str(img_report)])
    capsys.readouterr()
    assert img_report.is_file() and "q.png" in img_report.read_text(encoding="utf-8")

    json_report = tmp_path / "json_report.html"
    cli.main(["search", "red screen", "--json", "--html", str(json_report)])
    parsed = json.loads(capsys.readouterr().out)
    assert parsed == sample
    assert json_report.is_file()

    exported = {}
    monkeypatch.setattr(cli, "ensure_ffmpeg", lambda: None)
    monkeypatch.setattr(cli, "export_clips", lambda res, out_dir: exported.update(res=res, out_dir=out_dir) or [])
    both_report = tmp_path / "both_report.html"
    cli.main(["search", "red screen", "--export", str(tmp_path / "clips"), "--html", str(both_report)])
    assert exported["res"] == sample
    assert both_report.is_file()


def test_cli_json_thumbs(monkeypatch, tmp_path, capsys):
    video = _make_video(tmp_path / "demo.avi")
    sample = [{"score": 0.75, "video": video, "t": 0.2, "time": "0:00", "source": "visual"}]

    class Stub:
        def search(self, query, k, mode="auto", videos=None, window=3.0, t_min=None, t_max=None, sort="score"):
            return [dict(r) for r in sample]

    monkeypatch.setattr(cli.VidSearch, "load", classmethod(lambda cls, db: Stub()))

    cli.main(["search", "red screen", "--json", "--json-thumbs"])
    parsed = json.loads(capsys.readouterr().out)
    assert len(parsed) == 1
    assert parsed[0]["thumb"].startswith("data:image/jpeg;base64,")
    assert parsed[0]["video"] == video
