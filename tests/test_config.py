"""Offline configuration tests at the command dispatch boundary."""
from unittest.mock import Mock

import pytest

from vidsearch import cli


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "user"))
    for key in ("INDEX_FPS", "INDEX_ENCODER", "SEARCH_K", "SEARCH_MODE"):
        monkeypatch.delenv("VIDSEARCH_" + key, raising=False)
    vs = Mock()
    vs.load.return_value.search.return_value = []
    monkeypatch.setattr(cli, "VidSearch", vs)
    return vs


def test_index_precedence(tmp_path, monkeypatch, isolated):
    def settings(*flags):
        cli.main(["index", "clip.mp4", *flags])
        kw = isolated.call_args.kwargs
        return kw["fps"], kw["encoder"]

    assert settings() == (1.0, "siglip")
    user = tmp_path / "user" / "vidsearch" / "config.toml"
    user.parent.mkdir(parents=True)
    user.write_text('[index]\nfps = 2\nencoder = "mobileclip"')
    assert settings() == (2.0, "mobileclip")
    (tmp_path / ".vidsearch.toml").write_text("[index]\nfps = 3.5")
    assert settings() == (3.5, "siglip")
    monkeypatch.setenv("VIDSEARCH_INDEX_FPS", "4")
    assert settings() == (4.0, "siglip")
    assert settings("--fps", "1") == (1.0, "siglip")


def test_search_precedence(tmp_path, monkeypatch, isolated):
    (tmp_path / ".vidsearch.toml").write_text('[search]\nk = 10\nmode = "hybrid"')
    monkeypatch.setenv("VIDSEARCH_SEARCH_K", "7")
    cli.main(["search", "cat"])
    args, kw = isolated.load.return_value.search.call_args
    assert args == ("cat", 7)
    assert kw["mode"] == "hybrid"
    monkeypatch.setenv("VIDSEARCH_SEARCH_K", "bad")
    cli.main(["search", "cat", "-k", "5"])
    assert isolated.load.return_value.search.call_args.args == ("cat", 5)
    with pytest.raises(SystemExit, match="VIDSEARCH_SEARCH_K"):
        cli.main(["search", "cat"])


@pytest.mark.parametrize("entry,key", [
    ("[search]\nk = true", "search.k"), ("[search]\nk = 2.5", "search.k"),
    ('[search]\nmode = "unknown"', "search.mode"), ('[search]\ncsv = "out"', "search.csv"),
    ("[index]\nfps = nan", "index.fps"), ("[index]\nfps = -1", "index.fps"),
    ('[index]\nencoder = "unknown"', "index.encoder"), ("[index]\nfps = ???", "fps"),
    ("[search]\nk = [1,\n", "k:"),
    ("[typo]", "typo"), ("index = 1", "index"),
])
def test_bad_config_names_file_and_key(tmp_path, entry, key, isolated):
    path = tmp_path / ".vidsearch.toml"
    path.write_text(entry)
    with pytest.raises(SystemExit) as exc:
        cli.main(["info"])
    assert str(path) in str(exc.value) and key in str(exc.value)
    isolated.load.assert_not_called()
