"""--resume continues an interrupted indexing run (issue #102)."""
import os

import numpy as np
import pytest
from PIL import Image

from vidsearch.core import VidSearch
from vidsearch.encoders.base import Encoder
from vidsearch.extractors.base import Extractor
from vidsearch.indexes.numpy_index import NumpyIndex
from vidsearch.registry import register_encoder, register_extractor
from vidsearch.transcript import TranscriptIndex


@register_encoder("fake_resume_enc")
class _Enc(Encoder):
    dim = 4

    def encode_text(self, texts):
        return np.ones((len(texts), 4), dtype="float32")

    def encode_images(self, imgs):
        return np.ones((len(imgs), 4), dtype="float32")


@register_extractor("fake_resume_frames")
class _Frames(Extractor):
    def __init__(self, fps: float = 1.0):
        self.fps = fps

    def frames(self, path):
        if "torn" in os.path.basename(path):
            yield 0.0, Image.new("RGB", (4, 4))
            yield 1.0, Image.new("RGB", (4, 4))
            raise SystemExit("corrupt frame data")  # dies mid-decode, like a torn download
        yield 0.0, Image.new("RGB", (4, 4))
        yield 1.0, Image.new("RGB", (4, 4))


def _vs() -> VidSearch:
    vs = VidSearch.__new__(VidSearch)
    vs.encoder_name, vs.index_name, vs.extractor_name, vs.fps = "fake_resume_enc", "numpy", "fake_resume_frames", 1.0
    vs.encoder_kw = {}
    vs.encoder = _Enc()
    vs.extractor = _Frames()
    vs.batch_size = 32
    vs.index = NumpyIndex()
    vs.transcriber = None
    vs.transcript = TranscriptIndex()
    vs.ocr = None
    vs.ocr_every = 2.0
    vs.screen_text = TranscriptIndex(source="screen", file="screen_text.json")
    return vs


def _folder(tmp_path):
    for name in ("a.mp4", "b.mp4", "c.mp4"):
        (tmp_path / name).write_bytes(b"junk")  # never really opened; the extractor above is fake
    return tmp_path


def test_resume_skips_files_that_are_already_indexed(tmp_path, capsys):
    out = tmp_path / "index"
    _vs().add_path(str(_folder(tmp_path)), resume=True, save_to=str(out))

    second = _vs()
    second.index = NumpyIndex.load(str(out))  # a fresh run loading the saved index
    total = second.add_path(str(_folder(tmp_path)), resume=True, save_to=str(out))

    assert total == 0
    assert {m["video"] for m in second.index.metas} == {str(tmp_path / n) for n in ("a.mp4", "b.mp4", "c.mp4")}
    out_lines = capsys.readouterr().out.splitlines()
    skips = [line for line in out_lines if line.startswith("skipping ")]
    assert len(skips) == 3
    assert all("already indexed" in line for line in skips)


def test_new_files_are_added_while_finished_ones_are_kept(tmp_path, capsys):
    out = tmp_path / "index"
    folder = tmp_path / "videos"
    folder.mkdir()
    (folder / "a.mp4").write_bytes(b"junk")
    _vs().add_path(str(folder), resume=True, save_to=str(out))

    (folder / "b.mp4").write_bytes(b"junk")  # the user dropped a new video into the folder
    second = _vs()
    second.index = NumpyIndex.load(str(out))
    total = second.add_path(str(folder), resume=True, save_to=str(out))

    assert total == 2  # only b.mp4 was new (2 frames); a.mp4 was skipped
    metas = NumpyIndex.load(str(out)).metas
    assert {m["video"] for m in metas} == {str(folder / "a.mp4"), str(folder / "b.mp4")}
    assert len(metas) == 4  # a.mp4 kept its frames, b.mp4's were appended
    assert "skipping a.mp4" in capsys.readouterr().out


def test_crash_mid_folder_only_loses_the_file_in_progress(tmp_path):
    out = tmp_path / "index"
    folder = _folder(tmp_path)  # a.mp4, b.mp4, c.mp4; the fake extractor dies on "torn" names
    (folder / "b.mp4").unlink()
    (folder / "torn.mp4").write_bytes(b"junk")

    with pytest.raises(SystemExit):
        _vs().add_video(str(folder / "torn.mp4"))  # sanity: an explicit torn file fails loudly

    total = _vs().add_path(str(folder), resume=True, save_to=str(out))

    assert total == 4  # a.mp4 and c.mp4 succeeded (2 frames each); torn.mp4 died mid-decode
    saved = VidSearch.load(str(out))  # the periodic save already produced a valid index on disk
    assert {os.path.basename(m["video"]) for m in saved.index.metas} == {"a.mp4", "c.mp4"}


def test_resume_with_no_existing_index_behaves_like_a_normal_run(tmp_path):
    out = tmp_path / "fresh"
    total = _vs().add_path(str(_folder(tmp_path)), resume=True, save_to=str(out))

    assert total == 6
    saved = VidSearch.load(str(out))
    assert len(saved.index.metas) == 6


def test_single_file_resume_skips_when_already_indexed(tmp_path, capsys):
    video = tmp_path / "a.mp4"
    video.write_bytes(b"junk")
    vs = _vs()
    vs.add_video(str(video))

    assert vs.add_path(str(video), resume=True) == 0
    assert "skipping a.mp4: already indexed" in capsys.readouterr().out
    assert len(vs.index.metas) == 2  # unchanged: no duplicate frames added


def test_without_resume_flag_files_are_reindexed(tmp_path):
    """The default behaviour is unchanged: nothing is skipped."""
    vs = _vs()
    vs.add_path(str(_folder(tmp_path)))

    total = vs.add_path(str(_folder(tmp_path)))

    assert total == 6  # everything indexed again
    assert len(vs.index.metas) == 12  # duplicates allowed without --resume


def test_cli_resume_uses_existing_index_and_saves_per_video(monkeypatch, tmp_path):
    from vidsearch import cli

    calls = {}

    class _Recorder:
        def __init__(self, **kwargs):
            calls["ctor"] = kwargs

        def add_path(self, path, resume=False, save_to=None):
            calls["add_path"] = (path, resume, save_to)

        def save(self, out):
            calls["save"] = out

        @classmethod
        def load(cls, path):
            calls["load"] = path
            rec = cls.__new__(cls)
            rec.transcriber, rec.ocr = None, None
            return rec

    monkeypatch.setattr(cli, "VidSearch", _Recorder)

    out = tmp_path / "idx"
    cli.main(["index", "videos", "--resume", "-o", str(out)])  # no saved index yet: fresh run
    assert "ctor" in calls and "load" not in calls
    assert calls["add_path"] == ("videos", True, str(out))
    assert calls["save"] == str(out)

    out.mkdir()
    (out / "config.json").write_text("{}")
    calls.clear()
    cli.main(["index", "videos", "--resume", "-o", str(out)])  # interrupted run: load what exists
    assert calls["load"] == str(out)
    assert "ctor" not in calls
    assert calls["add_path"] == ("videos", True, str(out))


def test_cli_resume_reapplies_transcribe_flag_to_remaining_files(monkeypatch, tmp_path):
    from vidsearch import cli

    calls = {}

    class _Recorder:
        def __init__(self, **kwargs):
            self.transcriber, self.ocr = None, None

        def add_path(self, path, resume=False, save_to=None):
            pass

        def save(self, out):
            pass

        @classmethod
        def load(cls, path):
            rec = cls.__new__(cls)
            rec.transcriber, rec.ocr = None, None
            calls["rec"] = rec
            return rec

    def _fake_get(table, name, **kw):
        calls["get"] = (name, kw)
        return "fake-transcriber"

    monkeypatch.setattr(cli, "VidSearch", _Recorder)
    monkeypatch.setattr(cli, "get", _fake_get)

    out = tmp_path / "idx"
    out.mkdir()
    (out / "config.json").write_text("{}")
    cli.main(["index", "videos", "--resume", "--transcribe", "--whisper-model", "tiny", "-o", str(out)])

    assert calls["get"] == ("whisper", {"model": "tiny"})
    assert calls["rec"].transcriber == "fake-transcriber"

    calls.clear()
    cli.main(["index", "videos", "--resume", "-o", str(out)])  # without --transcribe nothing is attached
    assert "get" not in calls
    assert calls["rec"].transcriber is None
