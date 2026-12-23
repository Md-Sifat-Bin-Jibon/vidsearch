import io
import sys

import pytest

from vidsearch import cli
from vidsearch.output_format import FIELDS, check_template, format_hit

VISUAL = {"score": 0.183, "video": "/videos/summer.mp4", "t": 42.0, "time": "0:42", "source": "visual"}
SPEECH = {"score": 0.9, "video": "/videos/talk.mp4", "t": 195.5, "time": "3:15", "source": "speech",
          "text": "nine billion dollars"}


class _Tty(io.StringIO):
    def isatty(self):
        return True


class _FakeIndex:
    def __init__(self, hits):
        self.hits = hits

    def search(self, query, k, **kwargs):
        return list(self.hits)


def _search(monkeypatch, hits, *args, tty=False):
    monkeypatch.setattr(cli.VidSearch, "load", classmethod(lambda cls, path: _FakeIndex(hits)))
    out, err = (_Tty() if tty else io.StringIO()), io.StringIO()
    monkeypatch.setattr(sys, "stdout", out)
    monkeypatch.setattr(sys, "stderr", err)
    cli.main(["search", "anything", *args])
    return out.getvalue(), err.getvalue()


def test_every_documented_field():
    line = format_hit(SPEECH, "|".join("{%s}" % f for f in FIELDS))
    assert line == "3:15|195.5|talk.mp4|/videos/talk.mp4|0.9|speech|nine billion dollars"


def test_text_is_empty_for_visual_hits():
    assert format_hit(VISUAL, "[{text}]") == "[]"


def test_format_specs_work():
    assert format_hit(VISUAL, "{score:.2f} {seconds:>6.1f}") == "0.18   42.0"


def test_one_plain_line_per_hit(monkeypatch):
    out, _ = _search(monkeypatch, [VISUAL, SPEECH], "--format", "{time} {video} {score}")
    assert out.splitlines() == ["0:42 summer.mp4 0.183", "3:15 talk.mp4 0.9"]
    assert "█" not in out and "👁" not in out


def test_video_field_is_a_link_in_a_terminal(monkeypatch):
    out, _ = _search(monkeypatch, [VISUAL], "--format", "{video}", tty=True)
    assert "\x1b]8;;file://" in out and "summer.mp4" in out


def test_no_links_is_honoured(monkeypatch):
    out, _ = _search(monkeypatch, [VISUAL], "--format", "{video}", "--no-links", tty=True)
    assert out == "summer.mp4\n"


def test_no_matches_keeps_stdout_empty(monkeypatch):
    out, err = _search(monkeypatch, [], "--format", "{time}")
    assert out == ""
    assert "No matches found." in err


def test_weak_match_hint_goes_to_stderr(monkeypatch):
    weak = dict(VISUAL, score=0.01)
    out, err = _search(monkeypatch, [weak], "--format", "{time}")
    assert out == "0:42\n"
    assert "No strong match found" in err


def test_unknown_field_lists_valid_names():
    with pytest.raises(SystemExit, match=r"Unknown field '\{when\}'.*time, seconds, video, path, score, source, text"):
        check_template("{when} {video}")


def test_unnamed_field_is_rejected():
    with pytest.raises(SystemExit, match="fields need a name"):
        check_template("{} {video}")


def test_malformed_template_is_rejected():
    with pytest.raises(SystemExit, match="Invalid --format template"):
        check_template("{time")


def test_bad_spec_for_a_field_is_a_clear_error():
    with pytest.raises(SystemExit, match="Invalid --format template"):
        format_hit(VISUAL, "{video:.2f}")


def test_bad_template_fails_before_loading_the_index(monkeypatch):
    def must_not_load(cls, path):
        raise AssertionError("index loaded before the template was checked")

    monkeypatch.setattr(cli.VidSearch, "load", classmethod(must_not_load))
    with pytest.raises(SystemExit, match="Unknown field"):
        cli.main(["search", "anything", "--format", "{nope}"])


def test_json_and_format_together_is_an_error(monkeypatch):
    with pytest.raises(SystemExit, match="either --json or --format"):
        cli.main(["search", "anything", "--json", "--format", "{time}"])
