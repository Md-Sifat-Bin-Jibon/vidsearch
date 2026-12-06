import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest  # noqa: E402

pytest.importorskip("gradio")

from app import build_player_html, build_results_html, file_url, filter_hits  # noqa: E402


def test_file_url_quotes_path():
    assert file_url("/tmp/a b.mp4") == "/gradio_api/file=/tmp/a%20b.mp4"


def test_player_placeholder_has_id_no_video():
    out = build_player_html()
    assert 'id="vs-player"' in out
    assert "<video" not in out


def test_player_html_points_at_file_url():
    out = build_player_html("/tmp/vidsearch-gradio/x.mp4")
    assert '<video id="vs-player"' in out
    assert 'src="/gradio_api/file=/tmp/vidsearch-gradio/x.mp4"' in out


def test_results_html_seeks_and_escapes():
    hits = [{"score": 0.2, "video": '/tmp/vid "x".mp4', "t": 12.5, "time": "0:12"}]
    out = build_results_html(hits)
    assert "seekTo(12.5" in out
    assert "&quot;" in out
    assert "vid &quot;x&quot;.mp4" in out


def test_results_html_bar_capped():
    hits = [
        {"score": 0.3, "video": "/tmp/a.mp4", "t": 1, "time": "0:01"},
        {"score": 0.1, "video": "/tmp/b.mp4", "t": 2, "time": "0:02"},
    ]
    out = build_results_html(hits)
    assert "width:100%" in out
    assert "width:33%" in out


def test_filter_hits_drops_missing(tmp_path):
    alive = tmp_path / "a.mp4"
    alive.touch()
    hits = [
        {"score": 0.1, "video": str(alive), "t": 1, "time": "0:01"},
        {"score": 0.2, "video": str(tmp_path / "gone.mp4"), "t": 2, "time": "0:02"},
    ]
    assert [h["video"] for h in filter_hits(hits)] == [str(alive)]
    assert os.path.exists(str(alive))
