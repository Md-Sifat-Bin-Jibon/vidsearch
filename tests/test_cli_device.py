"""The --device flag must reach the encoder through encoder_kw (issue #17)."""
from vidsearch import cli


class _Recorder:
    """Stands in for VidSearch and records the constructor arguments."""

    last_kwargs = None

    def __init__(self, **kwargs):
        _Recorder.last_kwargs = kwargs

    def add_path(self, path, workers=1, incremental=False, save_to=None, max_download_mb=2000):
        self.path = path
        self.workers = workers

    def save(self, out):
        self.saved = out


def test_index_device_flag_reaches_encoder_kwargs(monkeypatch):
    monkeypatch.setattr(cli, "VidSearch", _Recorder)
    cli.main(["index", "video.mp4", "--device", "cuda"])
    assert _Recorder.last_kwargs["encoder_kw"] == {"device": "cuda"}


def test_index_without_device_keeps_auto_detect(monkeypatch):
    monkeypatch.setattr(cli, "VidSearch", _Recorder)
    cli.main(["index", "video.mp4"])
    assert _Recorder.last_kwargs["encoder_kw"] == {}
