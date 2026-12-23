"""Tests for `search --offset` pagination (issue #200)."""

import builtins
import json

import numpy as np
import pytest
from PIL import Image

from vidsearch import cli
from vidsearch.core import VidSearch
from vidsearch.indexes.numpy_index import NumpyIndex
from vidsearch.transcript import TranscriptIndex


class _StubEncoder:
    def encode_text(self, texts):
        return [np.array([1.0, 0.0], dtype="float32") for _ in texts]

    def encode_images(self, images):
        return [np.array([1.0, 0.0], dtype="float32") for _ in images]


def _vs():
    vs = VidSearch.__new__(VidSearch)
    vs.encoder = _StubEncoder()
    vs.index = NumpyIndex()
    vs.index.add(
        np.array(
            [[1.0, 0.0], [0.9, 0.1], [0.8, 0.2], [0.7, 0.3], [0.6, 0.4], [0.5, 0.5]],
            dtype="float32",
        ),
        [
            {"video": "/v/long.mp4", "t": 40.0},
            {"video": "/v/long.mp4", "t": 10.0},
            {"video": "/v/long.mp4", "t": 30.0},
            {"video": "/v/short.mp4", "t": 20.0},
            {"video": "/v/short.mp4", "t": 50.0},
            {"video": "/v/short.mp4", "t": 60.0},
        ],
    )
    vs.transcript = TranscriptIndex()
    vs.transcript.add("/v/long.mp4", 5.0, 6.0, "shared alpha")
    vs.transcript.add("/v/long.mp4", 35.0, 36.0, "shared beta")
    vs.transcript.add("/v/short.mp4", 15.0, 16.0, "shared gamma")
    vs.screen_text = TranscriptIndex(source="screen", file="screen_text.json")
    vs.screen_text.add("/v/long.mp4", 7.0, 8.0, "shared screen one")
    vs.screen_text.add("/v/long.mp4", 37.0, 38.0, "shared screen two")
    vs.screen_text.add("/v/short.mp4", 17.0, 18.0, "shared screen three")
    return vs


class _FakeIndex:
    def __init__(self, count=25):
        self.hits = [
            {
                "score": round(0.9 - i * 0.01, 4),
                "video": f"/v/v{i:02d}.mp4",
                "t": float(i),
                "time": f"0:{i:02d}",
                "source": "visual",
            }
            for i in range(count)
        ]
        self.requested = []

    def search(
        self,
        query,
        k,
        mode="auto",
        videos=None,
        window=3.0,
        t_min=None,
        t_max=None,
        sort="score",
        top_per_video=None,
        **kwargs,
    ):
        self.requested.append(k)
        return self.hits[:k]


def _use(monkeypatch, index):
    monkeypatch.setattr(cli.VidSearch, "load", classmethod(lambda cls, path: index))


def _json(monkeypatch, capsys, index, argv):
    _use(monkeypatch, index)
    cli.main(argv)
    return json.loads(capsys.readouterr().out)


def _json_pages(text):
    decoder = json.JSONDecoder()
    pages = []
    position = 0
    while position < len(text):
        while position < len(text) and text[position].isspace():
            position += 1
        if position >= len(text):
            break
        page, position = decoder.raw_decode(text, position)
        pages.append(page)
    return pages


def test_second_page_requests_k_plus_offset_and_returns_slice(monkeypatch, capsys):
    fake = _FakeIndex()
    page = _json(monkeypatch, capsys, fake, ["search", "q", "-k", "10", "--offset", "10", "--json"])
    assert fake.requested == [20]
    assert page == fake.hits[10:20]


def test_offset_zero_matches_omitted_offset(monkeypatch, capsys):
    first = _FakeIndex()
    default_page = _json(monkeypatch, capsys, first, ["search", "q", "--json"])
    second = _FakeIndex()
    zero_page = _json(monkeypatch, capsys, second, ["search", "q", "--offset", "0", "--json"])
    assert first.requested == [5]
    assert second.requested == [5]
    assert default_page == zero_page == first.hits[:5]


def test_last_page_and_offset_past_end(monkeypatch, capsys):
    fake = _FakeIndex()
    page = _json(monkeypatch, capsys, fake, ["search", "q", "-k", "10", "--offset", "20", "--json"])
    assert fake.requested == [30]
    assert page == fake.hits[20:25]

    # Offset exactly at the result count is an empty page, not a crash.
    exact_end = _FakeIndex()
    exact_end_page = _json(monkeypatch, capsys, exact_end, ["search", "q", "-k", "5", "--offset", "25", "--json"])
    assert exact_end.requested == [30]
    assert exact_end_page == []

    past_end = _FakeIndex()
    empty_page = _json(monkeypatch, capsys, past_end, ["search", "q", "-k", "5", "--offset", "99", "--json"])
    assert past_end.requested == [104]
    assert empty_page == []

    # A positive offset over an empty index also returns an empty page.
    no_hits = _FakeIndex(count=0)
    no_hits_page = _json(monkeypatch, capsys, no_hits, ["search", "q", "-k", "5", "--offset", "5", "--json"])
    assert no_hits.requested == [10]
    assert no_hits_page == []

    _use(monkeypatch, _FakeIndex())
    cli.main(["search", "q", "--offset", "99"])
    assert "No matches found." in capsys.readouterr().out


def test_negative_and_non_integer_offsets_fail_before_loading(monkeypatch):
    def _must_not_load(cls, path):
        raise AssertionError("index must not load for an invalid offset")

    monkeypatch.setattr(cli.VidSearch, "load", classmethod(_must_not_load))
    with pytest.raises(SystemExit, match="--offset must be >= 0"):
        cli.main(["search", "q", "--offset", "-1"])
    with pytest.raises(SystemExit) as exc:
        cli.main(["search", "q", "--offset", "nope"])
    assert exc.value.code == 2


@pytest.mark.parametrize("mode", ["auto", "visual", "speech", "text", "hybrid"])
def test_offset_is_applied_in_every_search_mode(mode, monkeypatch, capsys):
    vs = _vs()
    expected = vs.search("shared", k=3, mode=mode, window=0)[1:3]
    assert len(expected) == 2
    page = _json(
        monkeypatch,
        capsys,
        vs,
        ["search", "shared", "--mode", mode, "-k", "2", "--offset", "1", "--window", "0", "--json"],
    )
    assert page == expected


def test_offset_is_applied_after_sort_time(monkeypatch, capsys):
    vs = _vs()
    expected = vs.search("shared", k=3, mode="visual", window=0, sort="time")[1:3]
    score_page = vs.search("shared", k=3, mode="visual", window=0)[1:3]
    page = _json(
        monkeypatch,
        capsys,
        vs,
        [
            "search",
            "shared",
            "--mode",
            "visual",
            "--sort",
            "time",
            "-k",
            "2",
            "--offset",
            "1",
            "--window",
            "0",
            "--json",
        ],
    )
    assert page == expected
    assert [hit["t"] for hit in page] == [30.0, 40.0]
    assert page != score_page


def test_offset_applies_after_top_per_video(monkeypatch, capsys):
    vs = _vs()
    expected = vs.search("shared", k=2, mode="visual", window=0, top_per_video=1)[1:2]
    page = _json(
        monkeypatch,
        capsys,
        vs,
        [
            "search",
            "shared",
            "--mode",
            "visual",
            "-k",
            "1",
            "--offset",
            "1",
            "--top-per-video",
            "1",
            "--window",
            "0",
            "--json",
        ],
    )
    assert page == expected
    assert page[0]["video"] == "/v/short.mp4"


def test_offset_applies_after_window_merge(monkeypatch, capsys):
    vs = VidSearch.__new__(VidSearch)
    vs.encoder = _StubEncoder()
    vs.index = NumpyIndex()
    vs.index.add(
        np.array([[1.0, 0.0], [0.9, 0.1], [0.8, 0.2]], dtype="float32"),
        [
            {"video": "/v/a.mp4", "t": 5.0},
            {"video": "/v/a.mp4", "t": 6.0},
            {"video": "/v/b.mp4", "t": 20.0},
        ],
    )
    vs.transcript = TranscriptIndex()
    vs.screen_text = TranscriptIndex(source="screen", file="screen_text.json")
    expected = vs.search("anything", k=2, mode="visual", window=3)[1:2]
    page = _json(
        monkeypatch,
        capsys,
        vs,
        ["search", "anything", "--mode", "visual", "-k", "1", "--offset", "1", "--window", "3", "--json"],
    )
    assert page == expected
    assert page[0]["video"] == "/v/b.mp4"


def test_offset_applies_after_filters(monkeypatch, capsys):
    vs = _vs()
    expected = vs.search(
        "shared",
        k=3,
        mode="visual",
        window=0,
        videos=["short.mp4"],
        t_min=40,
        t_max=60,
    )[1:3]
    page = _json(
        monkeypatch,
        capsys,
        vs,
        [
            "search",
            "shared",
            "--mode",
            "visual",
            "--video",
            "short.mp4",
            "--from",
            "40",
            "--to",
            "60",
            "-k",
            "2",
            "--offset",
            "1",
            "--window",
            "0",
            "--json",
        ],
    )
    assert page == expected
    # t=20 ranks above t=50/60 for short.mp4; dropping --from/--to would
    # return [50, 60] instead, so this assertion detects lost time filters.
    assert [hit["t"] for hit in page] == [60.0]


def test_offset_works_for_image_search(monkeypatch, capsys, tmp_path):
    vs = _vs()
    image = tmp_path / "query.png"
    Image.new("RGB", (4, 4)).save(image)
    expected = vs.search_image(str(image), k=3, window=0)[1:3]
    page = _json(
        monkeypatch,
        capsys,
        vs,
        ["search", "--image", str(image), "-k", "2", "--offset", "1", "--window", "0", "--json"],
    )
    assert page == expected


def test_offset_applies_to_each_interactive_query(monkeypatch, capsys):
    fake = _FakeIndex()
    answers = iter(["first", "second", ""])
    monkeypatch.setattr(builtins, "input", lambda prompt="": next(answers))
    _use(monkeypatch, fake)
    cli.main(["search", "-k", "1", "--offset", "1", "--window", "0", "--json"])
    pages = _json_pages(capsys.readouterr().out)
    assert fake.requested == [2, 2]
    assert pages == [fake.hits[1:2], fake.hits[1:2]]


def test_all_outputs_receive_the_current_page(monkeypatch):
    fake = _FakeIndex()
    captured = {}

    def capture_print(res, as_json, links=True, **kwargs):  # **kwargs: tolerates later flags like color=
        captured.setdefault("print", []).append(res)

    monkeypatch.setattr(cli, "_print_results", capture_print)
    monkeypatch.setattr(cli, "ensure_ffmpeg", lambda: "ffmpeg")
    monkeypatch.setattr(cli, "export_clips", lambda res, out_dir: captured.setdefault("export", []).append(res) or [])
    monkeypatch.setattr(cli, "_write_outputs", lambda res, args: captured.setdefault("files", []).append(res))
    monkeypatch.setattr(
        cli,
        "write_html_report",
        lambda res, path, query="": captured.setdefault("html", []).append(res),
    )
    _use(monkeypatch, fake)
    cli.main(
        [
            "search",
            "q",
            "-k",
            "2",
            "--offset",
            "1",
            "--window",
            "0",
            "--export",
            "clips",
            "--csv",
            "out.csv",
            "--srt",
            "out.srt",
            "--html",
            "out.html",
            "--json",
        ]
    )
    page = fake.hits[1:3]
    assert captured["print"] == [page]
    assert captured["export"] == [page]
    assert captured["files"] == [page]
    assert captured["html"] == [page]


def test_terminal_output_shows_only_current_page(monkeypatch, capsys):
    _use(monkeypatch, _FakeIndex())
    cli.main(["search", "q", "-k", "2", "--offset", "1", "--window", "0", "--no-links"])
    out = capsys.readouterr().out
    assert "v01.mp4" in out and "v02.mp4" in out
    assert "v00.mp4" not in out and "v03.mp4" not in out


def test_search_help_lists_offset(capsys):
    with pytest.raises(SystemExit) as exc:
        cli.main(["search", "--help"])
    assert exc.value.code == 0
    assert "--offset" in capsys.readouterr().out
