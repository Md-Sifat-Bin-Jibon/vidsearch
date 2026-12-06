"""A weak best match should warn the user instead of silently returning junk (issue #15)."""
import json

from vidsearch import cli


def _results(score):
    return [{"score": score, "video": "/v/a.mp4", "t": 3.0, "time": "0:03", "source": "visual"}]


def test_weak_scores_print_no_strong_match_hint(capsys):
    cli._print_results(_results(0.03), as_json=False)
    captured = capsys.readouterr()
    assert "0:03" in captured.out  # results are still shown
    assert "No strong match found" in captured.err
    assert "0.030" in captured.err


def test_strong_scores_print_no_hint(capsys):
    cli._print_results(_results(0.42), as_json=False)
    assert capsys.readouterr().err == ""


def test_json_output_stays_clean(capsys):
    cli._print_results(_results(0.03), as_json=True)
    captured = capsys.readouterr()
    assert json.loads(captured.out)[0]["score"] == 0.03
    assert captured.err == ""


def test_no_matches_message_unchanged(capsys):
    cli._print_results([], as_json=False)
    captured = capsys.readouterr()
    assert captured.out.strip() == "No matches found."
    assert captured.err == ""
