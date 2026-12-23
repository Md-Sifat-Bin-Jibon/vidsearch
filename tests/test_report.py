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


def _decode_thumb(uri: str) -> Image.Image:
    assert uri.startswith("data:image/jpeg;base64,")
    raw = base64.b64decode(uri.split(",", 1)[1])
    img = Image.open(io.BytesIO(raw))
    img.load()
    return img


def test_extract_thumbnail_sizing_and_timestamps(tmp_path):
    landscape = _make_video(tmp_path / "landscape.avi", width=320, height=180, fps=5.0, frames=10)
    portrait = _make_video(tmp_path / "portrait.avi", width=180, height=320, fps=5.0, frames=4)
    narrow = _make_video(tmp_path / "narrow.avi", width=120, height=320, fps=5.0, frames=4)
    small = _make_video(tmp_path / "small.avi", width=64, height=48, fps=5.0, frames=4)
    wide = _make_video(tmp_path / "wide.avi", width=400, height=200, fps=5.0, frames=4)

    early = _decode_thumb(extract_thumbnail(landscape, 0.2, max_width=160, max_height=160, quality=75))
    late = _decode_thumb(extract_thumbnail(landscape, 1.4, max_width=160, max_height=160, quality=75))
    assert early.format == "JPEG" and early.size == (160, 90)
    assert late.format == "JPEG" and late.size == (160, 90)
    assert early.getpixel((80, 45))[0] > 200 and early.getpixel((80, 45))[2] < 50
    assert late.getpixel((80, 45))[2] > 200 and late.getpixel((80, 45))[0] < 50

    assert _decode_thumb(extract_thumbnail(portrait, 0.2, max_width=160, max_height=160, quality=75)).size == (90, 160)
    assert _decode_thumb(extract_thumbnail(narrow, 0.2, max_width=160, max_height=160, quality=75)).size == (60, 160)
    assert _decode_thumb(extract_thumbnail(small, 0.2, max_width=160, max_height=160, quality=75)).size == (64, 48)

    assert _decode_thumb(extract_thumbnail(portrait, 0.2)).size == (180, 320)
    assert _decode_thumb(extract_thumbnail(wide, 0.2)).size == (320, 160)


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
        def search(self, query, k, mode="auto", videos=None, window=3.0, t_min=None, t_max=None,
               sort="score", speakers=None):
            return sample

        def search_image(self, path, k, videos=None, window=3.0, t_min=None, t_max=None, sort="score"):
            return sample

    monkeypatch.setattr(cli.VidSearch, "load", classmethod(lambda cls, db: Stub()))

    text_report = tmp_path / "text_report.html"
    cli.main(["search", "red screen", "--html", str(text_report)])
    out = capsys.readouterr().err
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


def test_cli_json_thumbs_mixed_hits(monkeypatch, tmp_path, capsys):
    video = _make_video(tmp_path / "clip.avi", width=320, height=180, fps=5.0, frames=10)
    hits = [
        {"score": 0.9, "video": video, "t": 0.2, "time": "0:00", "source": "visual"},
        {"score": 0.8, "video": str(tmp_path / "missing.mp4"), "t": 1.0, "time": "0:01", "source": "speech"},
        {"score": 0.7, "video": "https://example.com/remote.mp4", "t": 2.0, "time": "0:02", "source": "visual"},
    ]

    class Stub:
        def search(self, query, k, **kwargs):
            return hits

    opened = []
    real_capture = cv2.VideoCapture
    monkeypatch.setattr(cli.VidSearch, "load", classmethod(lambda cls, db: Stub()))
    monkeypatch.setattr(cv2, "VideoCapture", lambda path, *a, **kw: opened.append(path) or real_capture(path, *a, **kw))

    cli.main(["search", "red", "--json", "--json-thumbs"])
    captured = capsys.readouterr()
    assert captured.err == ""
    parsed = json.loads(captured.out)
    assert [{k: v for k, v in h.items() if k != "thumb"} for h in parsed] == hits
    assert _decode_thumb(parsed[0]["thumb"]).size == (160, 90)
    assert "thumb" not in parsed[1] and "thumb" not in parsed[2]
    assert opened == [video]


def test_json_thumbs_recovers_from_media_errors(monkeypatch, tmp_path, capsys):
    first = _make_video(tmp_path / "first.avi", width=320, height=180, fps=5.0, frames=4)
    second = _make_video(tmp_path / "second.avi", width=320, height=180, fps=5.0, frames=10)
    hits = [
        {"score": 0.9, "video": first, "t": 0.2, "time": "0:00", "source": "visual"},
        {"score": 0.8, "video": second, "t": 1.4, "time": "0:01", "source": "visual"},
    ]

    released = []
    real_capture = cv2.VideoCapture

    class _BadCap:
        def isOpened(self):
            return True

        def set(self, *args):
            return True

        def read(self):
            raise cv2.error("corrupt frame")

        def release(self):
            released.append(True)

    with monkeypatch.context() as m:
        m.setattr(cv2, "VideoCapture", lambda p, *a, **kw: _BadCap() if p == first else real_capture(p, *a, **kw))
        cli._print_results(hits, as_json=True, json_thumbs=True)
    captured = capsys.readouterr()
    assert captured.err == "" and released == [True]
    parsed = json.loads(captured.out)
    assert [{k: v for k, v in h.items() if k != "thumb"} for h in parsed] == hits
    assert "thumb" not in parsed[0]
    assert _decode_thumb(parsed[1]["thumb"]).size == (160, 90)

    real_save = Image.Image.save
    calls = []

    def _fail_first_save(self, *args, **kwargs):
        calls.append(True)
        if len(calls) == 1:
            raise OSError("jpeg encode failed")
        return real_save(self, *args, **kwargs)

    with monkeypatch.context() as m:
        m.setattr(Image.Image, "save", _fail_first_save)
        cli._print_results(hits, as_json=True, json_thumbs=True)
    captured = capsys.readouterr()
    assert captured.err == ""
    parsed = json.loads(captured.out)
    assert [{k: v for k, v in h.items() if k != "thumb"} for h in parsed] == hits
    assert "thumb" not in parsed[0]
    assert _decode_thumb(parsed[1]["thumb"]).size == (160, 90)
