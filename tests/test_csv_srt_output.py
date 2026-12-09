"""Tests for --csv and --srt result output (issue #46)."""
import csv

from vidsearch import cli
from vidsearch.export import _srt_ts, write_csv, write_srt


def _results():
    return [
        {"score": 0.9, "video": "/v/summer.mp4", "t": 151.0, "time": "2:31", "source": "visual"},
        {"score": 0.5, "video": "/v/party.mp4", "t": 7.0, "time": "0:07", "source": "speech",
         "text": 'he said "hello, world"'},
    ]


def test_write_csv_rows_and_quoting(tmp_path):
    out = tmp_path / "hits.csv"
    write_csv(_results(), str(out))
    rows = list(csv.DictReader(open(out, encoding="utf-8")))
    assert len(rows) == 2
    assert rows[0]["rank"] == "1" and rows[0]["time"] == "2:31" and rows[0]["start"] == "151.0"
    assert rows[1]["video"] == "/v/party.mp4" and rows[1]["source"] == "speech"
    # commas and quotes inside the text survive the round trip
    assert rows[1]["text"] == 'he said "hello, world"'


def test_write_csv_empty_results_still_writes_header(tmp_path):
    out = tmp_path / "hits.csv"
    write_csv([], str(out))
    header = next(csv.reader(open(out, encoding="utf-8")))
    assert header == ["rank", "time", "start", "video", "source", "score", "text"]


def test_srt_timestamp_format():
    assert _srt_ts(0) == "00:00:00,000"
    assert _srt_ts(151.25) == "00:02:31,250"
    assert _srt_ts(3723.999) == "01:02:03,999"


def test_write_srt_entries_and_span(tmp_path):
    out = tmp_path / "chapters.srt"
    write_srt(_results(), str(out), span=3.0)
    blocks = [b for b in out.read_text(encoding="utf-8").split("\n\n") if b.strip()]
    assert len(blocks) == 2
    assert blocks[0].splitlines() == [
        "1",
        "00:02:28,000 --> 00:02:34,000",
        "summer.mp4 - score 0.9000",
    ]
    assert "00:00:04,000 --> 00:00:10,000" in blocks[1]
    assert '"he said "hello, world""' in blocks[1]


def test_write_srt_clamps_negative_start(tmp_path):
    out = tmp_path / "chapters.srt"
    write_srt([{"score": 0.9, "video": "/v/a.mp4", "t": 1.0, "time": "0:01"}], str(out), span=3.0)
    assert "00:00:00,000 --> 00:00:04,000" in out.read_text(encoding="utf-8")


def test_cli_writes_csv_and_srt(monkeypatch, tmp_path, capsys):
    class _FakeIndex:
        def search(self, query, k, mode="auto", videos=None, window=3.0, **kwargs):
            return _results()

    monkeypatch.setattr(cli.VidSearch, "load", classmethod(lambda cls, path: _FakeIndex()))
    csv_path, srt_path = tmp_path / "out.csv", tmp_path / "out.srt"
    cli.main(["search", "summer", "--csv", str(csv_path), "--srt", str(srt_path)])
    err_text = capsys.readouterr().err
    assert csv_path.exists() and srt_path.exists()
    assert "saved" in err_text and str(csv_path) in err_text


def test_cli_without_flags_writes_nothing(monkeypatch, tmp_path, capsys):
    class _FakeIndex:
        def search(self, query, k, mode="auto", videos=None, window=3.0, **kwargs):
            return _results()

    monkeypatch.setattr(cli.VidSearch, "load", classmethod(lambda cls, path: _FakeIndex()))
    cli.main(["search", "summer"])
    assert capsys.readouterr().err == ""
    assert list(tmp_path.iterdir()) == []
