import numpy as np

from vidsearch import cli
from vidsearch.cli import _print_results
from vidsearch.core import VidSearch
from vidsearch.encoders.base import Encoder
from vidsearch.registry import register_encoder


@register_encoder("fake_hi_enc")
class FakeSimilarEncoder(Encoder):
    """Offline stand-in: query and frames map to the same unit vector (score 1.0)."""

    def encode_images(self, images):
        return np.ones((len(images), 2), dtype="float32") / np.sqrt(2)

    def encode_text(self, texts):
        return np.ones((len(texts), 2), dtype="float32") / np.sqrt(2)


@register_encoder("fake_lo_enc")
class FakeOrthogonalEncoder(Encoder):
    """Offline stand-in: query is orthogonal to every frame (score 0.0)."""

    def encode_images(self, images):
        out = np.zeros((len(images), 2), dtype="float32")
        out[:, 0] = 1.0
        return out

    def encode_text(self, texts):
        out = np.zeros((len(texts), 2), dtype="float32")
        out[:, 1] = 1.0
        return out


def _saved_index(tmp_path, encoder):
    vs = VidSearch(encoder=encoder)
    vs.index.add(vs.encoder.encode_images([None]), [{"video": "/videos/clip.mp4", "t": 42.0}])
    vs.save(str(tmp_path))


def test_low_scores_report_no_good_match(tmp_path, capsys):
    _saved_index(tmp_path, "fake_lo_enc")
    cli.main(["search", "a red car", "--db", str(tmp_path)])
    out = capsys.readouterr().out
    assert "No good match found" in out
    assert "clip.mp4" not in out


def test_strong_match_is_still_printed(tmp_path, capsys):
    _saved_index(tmp_path, "fake_hi_enc")
    cli.main(["search", "a red car", "--db", str(tmp_path)])
    out = capsys.readouterr().out
    assert "clip.mp4" in out


def test_min_score_zero_keeps_every_hit(tmp_path, capsys):
    _saved_index(tmp_path, "fake_lo_enc")
    cli.main(["search", "a red car", "--db", str(tmp_path), "--min-score", "0"])
    out = capsys.readouterr().out
    assert "clip.mp4" in out


def test_json_mode_reports_empty_list_not_prose(tmp_path, capsys):
    _saved_index(tmp_path, "fake_lo_enc")
    cli.main(["search", "a red car", "--db", str(tmp_path), "--json"])
    out = capsys.readouterr().out
    assert out.strip() == "[]"


def test_hits_below_threshold_are_dropped(capsys):
    res = [
        {"score": 0.5, "video": "/v.mp4", "t": 10, "time": "0:10"},
        {"score": 0.05, "video": "/w.mp4", "t": 20, "time": "0:20"},
    ]
    _print_results(res, as_json=False, min_score=0.1)
    out = capsys.readouterr().out
    assert "v.mp4" in out and "w.mp4" not in out


def test_no_matches_message_is_unchanged(capsys):
    _print_results([], as_json=False, min_score=0.1)
    assert "No matches found." in capsys.readouterr().out
