"""Offline coverage for index settings recorded with the visual frames."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from vidsearch import cli
from vidsearch.core import VidSearch
from vidsearch.registry import ENCODERS, EXTRACTORS


class _Encoder:
    def __init__(self, model="base", pretrained="weights"):
        self.vector = [1, 0] if model == "base" else [0.6, 0.8]

    def encode_images(self, images):
        return np.tile(np.array(self.vector, dtype="float32"), (len(images), 1))

    def encode_text(self, texts):
        return np.tile(np.array([1, 0], dtype="float32"), (len(texts), 1))


class _OtherEncoder(_Encoder):
    def __init__(self, model="other", pretrained="weights"):
        super().__init__(model, pretrained)


class _Extractor:
    def __init__(self, fps):
        self.fps = fps

    def frames(self, path):
        kind = Path(path).stem
        if kind != "empty":
            yield 1 / self.fps, None
        if kind == "broken":
            raise ValueError("Synthetic decode failure")


@pytest.fixture
def library(tmp_path, monkeypatch):
    monkeypatch.setitem(ENCODERS, "test-encoder", _Encoder)
    monkeypatch.setitem(ENCODERS, "test-other", _OtherEncoder)
    monkeypatch.setitem(EXTRACTORS, "test-frames", _Extractor)
    monkeypatch.setitem(sys.modules, "torch", None)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "user-config"))
    (tmp_path / "videos").mkdir()
    return tmp_path / "index"


def _config(db):
    return json.loads((db / "config.json").read_text())


def _edit(db, **changes):
    cfg = _config(db)
    cfg.update(changes)
    (db / "config.json").write_text(json.dumps(cfg))


def _build(db, name, *options):
    Path("videos", f"{name}.mp4").touch()
    cli.main(["index", "videos", "-o", str(db), "--encoder", "test-encoder", "--extractor", "test-frames", *options])


def _search(db):
    cli.main(["search", "sample", "--db", str(db), "--json"])


def test_records_actual_settings_across_incremental_saves_and_rebuild(library):
    db = library
    _build(db, "a", "--fps", "2")
    batch = {"encoder": "test-encoder", "model": "base", "pretrained": "weights", "fps": 2, "frame_count": 1}
    assert _config(db)["batches"] == [batch]
    _build(db, "b", "--incremental", "--encoder", "test-other", "--fps", "8", "--model", "ignored")
    _build(db, "c", "--incremental", "--resume")
    assert _config(db)["batches"] == [batch, batch, batch]
    vectors = db / "vectors.npy"
    before = vectors.read_bytes()
    _build(db, "empty", "--incremental")
    assert _config(db)["batches"] == [batch, batch, batch]
    assert vectors.read_bytes() == before
    _build(db, "d")
    assert _config(db)["batches"] == [dict(batch, fps=1, frame_count=4)]


@pytest.mark.parametrize(
    ("changes", "differences", "second_score"),
    [
        ({"fps": 1}, (), 1.0),
        ({"encoder": "test-other"}, ("encoder",), 0.6),
        ({"fps": 2}, ("FPS",), 1.0),
        ({"encoder": "test-other", "fps": 2}, ("encoder", "FPS"), 0.6),
        ({"encoder_kw": {"model": "custom"}}, ("encoder", "custom"), 0.6),
        ({"encoder_kw": {"pretrained": "new-weights"}}, ("encoder", "new-weights"), 1.0),
        ({"encoder_kw": {"model": "base", "pretrained": "weights"}}, (), 1.0),
    ],
)
def test_cli_reports_mixed_index_and_preserves_results(library, capsys, changes, differences, second_score):
    db = library
    _build(db, "a")
    _edit(db, **changes)
    _build(db, "b", "--incremental")
    _build(db, "c", "--incremental")
    capsys.readouterr()

    cli.main(["info", "--db", str(db)])
    info = capsys.readouterr().out
    cli.main(["doctor", "--db", str(db)])
    doctor = capsys.readouterr().out
    _search(db)
    result = capsys.readouterr()
    assert [row["score"] for row in json.loads(result.out)] == [1.0, second_score, second_score]
    assert result.err.count("Warning:") == bool(differences)
    for output in (info, doctor, result.err):
        assert ("Mixed index" in output) == bool(differences)
        if differences:
            summary = next(line for line in output.splitlines() if "Mixed index" in line)
            assert all(field in summary for field in differences)


@pytest.mark.parametrize(
    ("change", "expected"),
    [({"encoder": "test-other"}, "encoders differ"), ({"fps": 2}, "FPS differs")],
)
def test_manual_top_level_edit_is_detected_before_an_append(library, capsys, change, expected):
    db = library
    _build(db, "a")
    capsys.readouterr()
    _search(db)
    assert not capsys.readouterr().err
    _edit(db, **change)
    _search(db)
    result = capsys.readouterr()
    assert len(json.loads(result.out)) == 1
    assert "Mixed index" in result.err and expected in result.err


def test_legacy_index_stays_searchable_and_new_batches_leave_history_unknown(library, capsys):
    db = library
    _build(db, "a")
    cfg = _config(db)
    for key in ("batches", "fps", "format_version"):
        cfg.pop(key, None)
    path = db / "config.json"
    legacy = json.dumps(cfg)
    path.write_text(legacy)
    capsys.readouterr()

    for command in ("info", "doctor"):
        cli.main([command, "--db", str(db)])
        assert "Incomplete batch history" in capsys.readouterr().out
    _search(db)
    result = capsys.readouterr()
    assert len(json.loads(result.out)) == 1
    assert not result.err
    assert path.read_text() == legacy

    _build(db, "b", "--incremental", "--fps", "3")
    assert _config(db)["batches"] == [
        {"encoder": "test-encoder", "model": "base", "pretrained": "weights", "fps": 1.0, "frame_count": 1}
    ]
    capsys.readouterr()
    cli.main(["doctor", "--db", str(db)])
    assert "Incomplete batch history" in capsys.readouterr().out
    _search(db)
    result = capsys.readouterr()
    assert len(json.loads(result.out)) == 2
    assert not result.err


@pytest.mark.parametrize(
    "batches",
    [
        None,
        [{"encoder": "test-other", "fps": True, "frame_count": 1}],
        [{"encoder": "test-encoder", "fps": 1, "frame_count": 2}],
        [{"encoder": "test-other", "frame_count": 1}],
        [{"fps": 2, "frame_count": 1}],
    ],
)
def test_bad_batch_metadata_is_reported_without_claiming_mixed_vectors(library, capsys, batches):
    db = library
    _build(db, "a")
    _edit(db, batches=batches)
    capsys.readouterr()
    for command in ("info", "doctor"):
        cli.main([command, "--db", str(db)])
        output = capsys.readouterr().out
        assert "Invalid batch metadata" in output
        assert "Mixed index" not in output
    _search(db)
    result = capsys.readouterr()
    assert len(json.loads(result.out)) == 1
    assert not result.err


@pytest.mark.parametrize(
    ("saved_count", "batch_count", "extra_batches", "diagnostic"),
    [
        (150, 100, [], "Batches record 200 frames, but the index reports 150."),
        (True, 75, [], "frame_count must be a non-negative integer."),
        ("150", 75, [], "frame_count must be a non-negative integer."),
        (-1, 75, [], "frame_count must be a non-negative integer."),
        (150, 75, [{"encoder": "unknown", "fps": 3}], "Invalid batch metadata"),
    ],
)
def test_invalid_metadata_does_not_hide_known_conflicts(
    library, capsys, monkeypatch, saved_count, batch_count, extra_batches, diagnostic
):
    db = library
    monkeypatch.setitem(ENCODERS, "encoder-a", _Encoder)
    monkeypatch.setitem(ENCODERS, "encoder-b", _OtherEncoder)
    vs = VidSearch(encoder="encoder-b", extractor="test-frames", fps=2)
    for video, encoder in (("a.mp4", _Encoder()), ("b.mp4", _OtherEncoder())):
        vs.index.add(encoder.encode_images([None] * 75), [{"video": video, "t": float(t)} for t in range(75)])
    vs.save(str(db))
    search = ["search", "sample", "--db", str(db), "--json", "--window", "0", "-k", "150"]
    cli.main(search)
    expected = json.loads(capsys.readouterr().out)
    assert [hit["score"] for hit in expected] == [1.0] * 75 + [0.6] * 75

    _edit(db, frame_count=saved_count, batches=[
        {"encoder": "encoder-a", "fps": 1, "frame_count": batch_count},
        {"encoder": "encoder-b", "fps": 2, "frame_count": batch_count},
        *extra_batches,
    ])
    for command in ("info", "doctor"):
        assert cli.main([command, "--db", str(db)]) == cli.EXIT_OK
        out = capsys.readouterr().out
        assert "Mixed index. encoders differ ('encoder-a', 'encoder-b'), FPS differs (1, 2)." in out
        assert "Invalid batch metadata" in out and diagnostic in out
    assert cli.main(search) == cli.EXIT_OK
    result = capsys.readouterr()
    assert json.loads(result.out) == expected
    assert result.err.splitlines() == ["Warning: Mixed index. encoders differ ('encoder-a', 'encoder-b'), "
                                       "FPS differs (1, 2)."]


def test_missing_model_history_does_not_imply_a_conflict(library, capsys):
    db = library
    _build(db, "a")
    _edit(db, encoder_kw={"model": "custom", "pretrained": "new-weights"},
          batches=[{"encoder": "test-encoder", "fps": 1, "frame_count": 1}])
    _build(db, "b", "--incremental")
    capsys.readouterr()
    _search(db)
    result = capsys.readouterr()
    assert len(json.loads(result.out)) == 2
    assert not result.err


def test_partial_failure_tracks_only_frames_successfully_added(library):
    db = library
    cli.main([
        "index", "videos", "-o", str(db), "--encoder", "test-encoder", "--extractor", "test-frames",
    ])
    assert _config(db)["batches"] == []
    vs = VidSearch(encoder="test-encoder", extractor="test-frames", batch_size=1)
    assert vs.add_video("empty.mp4", verbose=False) == 0
    with pytest.raises(ValueError, match="Synthetic decode failure"):
        vs.add_video("broken.mp4", verbose=False)
    vs.save(str(db))
    assert [batch["frame_count"] for batch in _config(db)["batches"]] == [1]


def test_default_doctor_checks_metadata_without_opening_vectors(library, capsys):
    db = library.with_name(".vidsearch")
    _build(db, "a")
    _edit(db, fps=2)
    (db / "vectors.npy").unlink()
    capsys.readouterr()
    assert cli.main(["doctor"]) == cli.EXIT_OK
    assert "Mixed index. FPS differs" in capsys.readouterr().out


def test_doctor_without_an_index_keeps_its_exit_convention(library, capsys):
    assert cli.main(["doctor"]) == cli.EXIT_OK
    out = capsys.readouterr().out
    assert "optional extras" in out
    assert "index settings" not in out
    assert cli.main(["doctor", "--db", str(library)]) == cli.EXIT_OK
    assert "No index found" in capsys.readouterr().out


def test_interactive_and_image_search_warn_once_per_command(library, capsys, monkeypatch):
    db = library
    _build(db, "a")
    _edit(db, fps=2)
    capsys.readouterr()
    queries = iter(["first", "second", ""])
    monkeypatch.setattr("builtins.input", lambda prompt: next(queries))
    cli.main(["search", "--db", str(db), "--no-color"])
    result = capsys.readouterr()
    assert result.err.count("Warning: Mixed index") == 1
    assert result.out.count("a.mp4") == 2

    Image.new("RGB", (2, 2)).save("query.png")
    cli.main(["search", "--image", "query.png", "--db", str(db), "--json"])
    result = capsys.readouterr()
    assert result.err.count("Warning: Mixed index") == 1
    assert len(json.loads(result.out)) == 1
