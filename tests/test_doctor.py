"""`vidsearch doctor`: diagnostics that must never crash and never touch a model."""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import textwrap
import types
from pathlib import Path

import pytest

from vidsearch import cli, doctor


def _fake_torch(cuda=True, mps=False):
    torch = types.ModuleType("torch")
    torch.__version__ = "9.9.9"
    torch.version = types.SimpleNamespace(cuda="12.4")
    torch.cuda = types.SimpleNamespace(is_available=lambda: cuda, get_device_name=lambda index: "FakeGPU")
    torch.backends = types.SimpleNamespace(mps=types.SimpleNamespace(is_available=lambda: mps))
    return torch


def _info(**overrides):
    info = {
        "version": "0.2.0",
        "python": {"version": "3.12.1", "executable": "/venv/bin/python"},
        "platform": "Linux-test",
        "torch": {"version": "2.5.0", "cuda_build": None, "cuda": False, "cuda_device": None, "mps": False},
        "ffmpeg": {"path": "/usr/bin/ffmpeg", "version": "7.1"},
        "extras": {
            "pyav": True,
            "scene": False,
            "faiss": False,
            "chroma": False,
            "speech": True,
            "ocr": False,
            "app": False,
        },
        "cache": {"path": "/home/u/.cache/huggingface/hub", "bytes": 800 * 1024 * 1024},
    }
    info.update(overrides)
    return info


@pytest.fixture(autouse=True)
def _bare_environment(monkeypatch, tmp_path):
    """Pretend torch, every extra and ffmpeg are missing and the model cache is empty; tests opt in to more."""
    for module in doctor.EXTRAS.values():
        monkeypatch.setitem(sys.modules, module, None)
    monkeypatch.setitem(sys.modules, "torch", None)
    monkeypatch.setattr(doctor.shutil, "which", lambda name: None)
    for var in ("VIDSEARCH_CACHE", "HF_HUB_CACHE", "HF_HOME", "XDG_CACHE_HOME"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "hub"))


# ---- torch ----


def test_torch_missing_is_none():
    assert doctor.torch_info() is None


def test_torch_with_cuda(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", _fake_torch(cuda=True))
    info = doctor.torch_info()
    assert info["version"] == "9.9.9"
    assert info["cuda"] is True
    assert info["cuda_device"] == "FakeGPU"
    assert info["cuda_build"] == "12.4"
    assert info["mps"] is False


def test_torch_with_mps_only(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", _fake_torch(cuda=False, mps=True))
    info = doctor.torch_info()
    assert info["cuda"] is False
    assert info["cuda_device"] is None
    assert info["mps"] is True


def test_broken_torch_is_reported_not_raised(monkeypatch):
    torch = _fake_torch()

    def boom():
        raise RuntimeError("driver exploded")

    torch.cuda.is_available = boom
    monkeypatch.setitem(sys.modules, "torch", torch)
    assert "driver exploded" in doctor.torch_info()["error"]


@pytest.mark.parametrize("error", [RuntimeError("meta finder broke"), ImportError("parent package broke")])
def test_torch_discovery_error_is_reported_not_raised(error, monkeypatch):
    monkeypatch.delitem(sys.modules, "torch", raising=False)

    def boom(name):
        raise error

    monkeypatch.setattr(doctor.importlib.util, "find_spec", boom)
    assert type(error).__name__ in doctor.torch_info()["error"]


def test_torch_absent_from_find_spec_is_none(monkeypatch):
    monkeypatch.delitem(sys.modules, "torch", raising=False)
    monkeypatch.setattr(doctor.importlib.util, "find_spec", lambda name: None)
    assert doctor.torch_info() is None


# ---- ffmpeg ----


def test_ffmpeg_missing():
    assert doctor.ffmpeg_info() == {"path": None, "version": None}


def test_ffmpeg_version_is_parsed(monkeypatch):
    out = "ffmpeg version 7.1 Copyright (c) 2000-2026 the FFmpeg developers\nbuilt with gcc\n"
    monkeypatch.setattr(doctor.shutil, "which", lambda name: "/usr/bin/ffmpeg")
    monkeypatch.setattr(
        doctor.subprocess, "run", lambda cmd, **kwargs: subprocess.CompletedProcess(cmd, 0, stdout=out, stderr="")
    )
    assert doctor.ffmpeg_info() == {"path": "/usr/bin/ffmpeg", "version": "7.1"}


def test_ffmpeg_version_is_parsed_from_bytes(monkeypatch):
    out = b"ffmpeg version 7.1 Copyright (c) 2000-2026 the FFmpeg developers\r\nbuilt with \xff\n"
    monkeypatch.setattr(doctor.shutil, "which", lambda name: "/usr/bin/ffmpeg")
    monkeypatch.setattr(
        doctor.subprocess, "run", lambda cmd, **kwargs: subprocess.CompletedProcess(cmd, 0, stdout=out, stderr=b"")
    )
    assert doctor.ffmpeg_info() == {"path": "/usr/bin/ffmpeg", "version": "7.1"}


def test_ffmpeg_real_invalid_bytes_do_not_print_a_traceback(monkeypatch, capfd):
    real_run = subprocess.run

    def fake_ffmpeg(cmd, **kwargs):
        return real_run([sys.executable, "-c", "import os; os.write(1, bytes([255]))"], **kwargs)

    monkeypatch.setattr(doctor.shutil, "which", lambda name: "qa-ffmpeg")
    monkeypatch.setattr(doctor.subprocess, "run", fake_ffmpeg)
    assert doctor.ffmpeg_info() == {"path": "qa-ffmpeg", "version": None}
    captured = capfd.readouterr()
    assert "Traceback" not in captured.err
    assert "UnicodeDecodeError" not in captured.err


def test_ffmpeg_that_cannot_run_still_reports_its_path(monkeypatch):
    def broken(cmd, **kwargs):
        raise OSError("exec format error")

    monkeypatch.setattr(doctor.shutil, "which", lambda name: "/usr/bin/ffmpeg")
    monkeypatch.setattr(doctor.subprocess, "run", broken)
    assert doctor.ffmpeg_info() == {"path": "/usr/bin/ffmpeg", "version": None}


def test_ffmpeg_undecodable_output_reports_path_without_version(monkeypatch):
    def undecodable(cmd, **kwargs):
        raise UnicodeDecodeError("gbk", b"\xff", 0, 1, "invalid byte")

    monkeypatch.setattr(doctor.shutil, "which", lambda name: "/usr/bin/ffmpeg")
    monkeypatch.setattr(doctor.subprocess, "run", undecodable)
    assert doctor.ffmpeg_info() == {"path": "/usr/bin/ffmpeg", "version": None}


def test_ffmpeg_missing_stdout_reports_path_without_version(monkeypatch):
    monkeypatch.setattr(doctor.shutil, "which", lambda name: "/usr/bin/ffmpeg")
    monkeypatch.setattr(
        doctor.subprocess,
        "run",
        lambda cmd, **kwargs: subprocess.CompletedProcess(cmd, 0, stdout=None, stderr=""),
    )
    assert doctor.ffmpeg_info() == {"path": "/usr/bin/ffmpeg", "version": None}


# ---- extras ----


def test_extras_follow_installed_modules(monkeypatch):
    monkeypatch.setitem(sys.modules, "faster_whisper", types.ModuleType("faster_whisper"))
    extras = doctor.extras_status()
    assert extras["speech"] is True
    assert extras["ocr"] is False
    assert set(extras) == {"pyav", "scene", "faiss", "chroma", "lancedb", "speech", "diarize", "ocr", "yt",
                           "completion", "app", "watch"}


# ---- model cache ----


def test_cache_dir_prefers_vidsearch_cache(monkeypatch, tmp_path):
    monkeypatch.setenv("VIDSEARCH_CACHE", str(tmp_path / "vid"))
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "hub"))
    assert doctor.hf_cache_dir() == str(tmp_path / "vid" / "open_clip")


def test_cache_dir_honours_hf_hub_cache(monkeypatch, tmp_path):
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "custom"))
    assert doctor.hf_cache_dir() == str(tmp_path / "custom")


def test_cache_dir_falls_back_to_hf_home(monkeypatch, tmp_path):
    monkeypatch.delenv("HF_HUB_CACHE")
    monkeypatch.setenv("HF_HOME", str(tmp_path / "home"))
    assert doctor.hf_cache_dir() == str(tmp_path / "home" / "hub")


def test_cache_dir_uses_xdg_cache_home(monkeypatch, tmp_path):
    monkeypatch.delenv("HF_HUB_CACHE")
    monkeypatch.delenv("HF_HOME", raising=False)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg"))
    assert doctor.hf_cache_dir() == str(tmp_path / "xdg" / "huggingface" / "hub")


def test_cache_dir_default_lives_under_the_home_folder(monkeypatch):
    for var in ("HF_HUB_CACHE", "HF_HOME", "XDG_CACHE_HOME"):
        monkeypatch.delenv(var, raising=False)
    assert doctor.hf_cache_dir().endswith(os.path.join("huggingface", "hub"))


def test_dir_size_skips_symlinks(tmp_path):
    blobs = tmp_path / "blobs"
    snapshot = tmp_path / "snapshots" / "rev"
    blobs.mkdir()
    snapshot.mkdir(parents=True)
    (blobs / "abc").write_bytes(b"x" * 1000)
    try:
        os.symlink(os.path.join("..", "..", "blobs", "abc"), snapshot / "model.bin")
    except (OSError, NotImplementedError):
        pytest.skip("symlinks are not available here")
    assert doctor.dir_size(str(tmp_path)) == 1000


def test_dir_size_of_missing_folder_is_none(tmp_path):
    assert doctor.dir_size(str(tmp_path / "nope")) is None


def test_dir_size_of_empty_folder_is_zero(tmp_path):
    assert doctor.dir_size(str(tmp_path)) == 0


def test_extras_status_survives_discovery_errors(monkeypatch):
    real_has_module = doctor._has_module

    def flaky(name):
        if name == "faiss":
            raise RuntimeError("broken meta path finder")
        return real_has_module(name)

    monkeypatch.setitem(sys.modules, "faster_whisper", types.ModuleType("faster_whisper"))
    monkeypatch.setattr(doctor, "_has_module", flaky)
    extras = doctor.extras_status()
    assert extras["faiss"] is False
    assert extras["speech"] is True
    assert set(extras) == set(doctor.EXTRAS)


# ---- JSON contract ----


def test_json_info_matches_the_documented_contract():
    data = doctor.json_info(_info())
    assert set(data) == {"schema_version", "versions", "torch_status", "devices", "extras", "cache"}
    assert data["schema_version"] == 1
    assert data["versions"] == {
        "vidsearch": "0.2.0",
        "python": "3.12.1",
        "torch": "2.5.0",
        "cuda_build": None,
        "ffmpeg": "7.1",
    }
    assert data["torch_status"] == "ok"
    assert data["devices"] == {"cuda": False, "mps": False, "cuda_device": None}
    assert data["extras"] == {
        "pyav": True,
        "scene": False,
        "faiss": False,
        "chroma": False,
        "lancedb": False,
        "speech": True,
        "diarize": False,
        "ocr": False,
        "yt": False,
        "completion": False,
        "watch": False,
        "app": False,
    }
    assert data["cache"] == {"bytes": 800 * 1024 * 1024}
    assert "path" not in data["cache"]


@pytest.mark.parametrize(
    ("torch", "status", "devices", "version", "cuda_build"),
    [
        (None, "missing", {"cuda": False, "mps": False, "cuda_device": None}, None, None),
        ({"error": "RuntimeError: boom"}, "broken", {"cuda": False, "mps": False, "cuda_device": None}, None, None),
        (
            {"version": "2.5.0", "cuda_build": None, "cuda": False, "cuda_device": None, "mps": False},
            "ok",
            {"cuda": False, "mps": False, "cuda_device": None},
            "2.5.0",
            None,
        ),
        (
            {"version": "2.5.0", "cuda_build": "12.4", "cuda": True, "cuda_device": "FakeGPU", "mps": False},
            "ok",
            {"cuda": True, "mps": False, "cuda_device": "FakeGPU"},
            "2.5.0",
            "12.4",
        ),
        (
            {"version": "2.5.0", "cuda_build": None, "cuda": False, "cuda_device": None, "mps": True},
            "ok",
            {"cuda": False, "mps": True, "cuda_device": None},
            "2.5.0",
            None,
        ),
        (
            {"version": "2.5.0", "cuda_build": "12.4", "cuda": False, "cuda_device": None, "mps": False},
            "ok",
            {"cuda": False, "mps": False, "cuda_device": None},
            "2.5.0",
            "12.4",
        ),
    ],
)
def test_json_info_torch_status_and_devices(torch, status, devices, version, cuda_build):
    data = doctor.json_info(_info(torch=torch))
    assert data["torch_status"] == status
    assert data["devices"] == devices
    assert data["versions"]["torch"] == version
    assert data["versions"]["cuda_build"] == cuda_build


def test_json_info_keeps_missing_ffmpeg_and_cache_nullable():
    info = _info(
        ffmpeg={"path": "/usr/bin/ffmpeg", "version": None},
        cache={"path": "/c", "bytes": None},
    )
    data = doctor.json_info(info)
    assert data["versions"]["ffmpeg"] is None
    assert data["cache"]["bytes"] is None
    assert doctor.json_info(_info(cache={"path": "/c", "bytes": 0}))["cache"]["bytes"] == 0


# ---- report ----


def test_collect_with_nothing_installed_does_not_crash():
    info = doctor.collect()
    assert info["torch"] is None
    assert not any(info["extras"].values())
    assert info["ffmpeg"]["path"] is None
    assert info["cache"]["bytes"] is None
    assert "not installed" in doctor.render(info)


def test_render_shows_each_fact():
    text = doctor.render(_info())
    assert "0.2.0" in text
    assert "3.12.1  (/venv/bin/python)" in text
    assert "2.5.0" in text
    assert "7.1  (/usr/bin/ffmpeg)" in text
    assert "800.0 MB  (/home/u/.cache/huggingface/hub)" in text


def test_render_gives_an_install_hint_only_for_missing_extras():
    text = doctor.render(_info())
    assert 'pip install "vidsearch[ocr]"' in text
    assert 'pip install "vidsearch[speech]"' not in text


def test_render_explains_missing_pieces():
    text = doctor.render(_info(torch=None, ffmpeg={"path": None, "version": None}, cache={"path": "/c", "bytes": None}))
    assert "not installed" in text
    assert "not found  (needed for --export)" in text
    assert "not found  (/c)" in text


def test_render_reports_broken_torch():
    text = doctor.render(_info(torch={"error": "RuntimeError: boom"}))
    assert "broken install: RuntimeError: boom" in text


def test_render_shows_cuda_device_and_build():
    torch = {"version": "2.5.0", "cuda_build": "12.4", "cuda": True, "cuda_device": "FakeGPU", "mps": True}
    text = doctor.render(_info(torch=torch))
    assert "available: FakeGPU  (torch built for CUDA 12.4)" in text
    assert "not available" not in text


# ---- CLI ----


def test_doctor_command_prints_the_report(monkeypatch, capsys):
    monkeypatch.setattr(cli.doctor, "collect", lambda: _info())
    cli.main(["doctor"])
    out = capsys.readouterr().out
    assert "python" in out
    assert "optional extras" in out


def test_doctor_human_output_is_unchanged(monkeypatch, capsys):
    info = _info()
    monkeypatch.setattr(cli.doctor, "collect", lambda: info)
    cli.main(["doctor"])
    assert capsys.readouterr().out == doctor.render(info) + "\n"


def test_doctor_json_prints_one_parseable_object(monkeypatch, capsys):
    info = _info()
    monkeypatch.setattr(cli.doctor, "collect", lambda: info)
    cli.main(["doctor", "--json"])
    assert json.loads(capsys.readouterr().out) == doctor.json_info(info)


def test_doctor_json_quarantines_probe_stdout_in_process(monkeypatch, capsys):
    info = _info()

    def noisy_collect():
        print("print-banner")
        sys.stdout.buffer.write(b"binary-banner\n")
        os.write(1, b"fd-banner\n")
        return info

    monkeypatch.setattr(cli.doctor, "collect", noisy_collect)
    cli.main(["doctor", "--json"])
    out = capsys.readouterr().out
    assert json.loads(out) == doctor.json_info(info)
    assert "banner" not in out


def test_doctor_json_works_without_temp_files(monkeypatch, capsys):
    def unavailable(*args, **kwargs):
        raise PermissionError("temp unavailable")

    monkeypatch.setattr(tempfile, "TemporaryFile", unavailable)
    info = _info()
    monkeypatch.setattr(cli.doctor, "collect", lambda: info)
    cli.main(["doctor", "--json"])
    assert json.loads(capsys.readouterr().out) == doctor.json_info(info)


def test_doctor_json_still_captures_python_output_when_fd_setup_fails(monkeypatch, capsys):
    def broken_dup(fd):
        raise OSError("fd 1 unavailable")

    monkeypatch.setattr(
        cli,
        "os",
        types.SimpleNamespace(
            dup=broken_dup,
            open=os.open,
            O_WRONLY=os.O_WRONLY,
            devnull=os.devnull,
            dup2=os.dup2,
            close=os.close,
        ),
    )
    info = _info()

    def noisy_collect():
        print("print-banner")
        sys.stdout.buffer.write(b"binary-banner\n")
        return info

    monkeypatch.setattr(cli.doctor, "collect", noisy_collect)
    cli.main(["doctor", "--json"])
    out = capsys.readouterr().out
    assert json.loads(out) == doctor.json_info(info)
    assert "banner" not in out


def test_doctor_output_tolerates_missing_stdout(monkeypatch):
    info = _info()
    monkeypatch.setattr(cli.doctor, "collect", lambda: info)
    monkeypatch.setattr(sys, "stdout", None)
    cli.main(["doctor", "--json"])
    cli.main(["doctor"])


def test_doctor_json_quarantines_probe_stdout(tmp_path):
    script = tmp_path / "noisy_doctor.py"
    script.write_text(
        textwrap.dedent(
            """
            import os
            import sys

            from vidsearch import cli, doctor

            info = {
                "version": "test",
                "python": {"version": "3.11", "executable": sys.executable},
                "platform": "test",
                "torch": {"version": "2.5.0", "cuda_build": "12.4", "cuda": True,
                          "cuda_device": "FakeGPU", "mps": False},
                "ffmpeg": {"path": "/ffmpeg", "version": "7.1"},
                "extras": {name: False for name in doctor.EXTRAS},
                "cache": {"path": "/cache", "bytes": 0},
            }

            saved_stdout = sys.stdout

            def noisy():
                print("print-banner")
                sys.stdout.buffer.write(b"binary-banner\\n")
                os.write(1, b"fd-banner\\n")
                saved_stdout.write("saved-text-banner\\n")
                saved_stdout.buffer.write(b"saved-buffer-banner\\n")
                sys.__stdout__.write("dunder-text-banner\\n")
                sys.__stdout__.buffer.write(b"dunder-buffer-banner\\n")
                return info

            doctor.collect = noisy
            cli.main(["doctor", "--json"])
            """
        ).strip()
        + "\n",
        encoding="utf-8",
    )
    repo_root = Path(__file__).resolve().parents[1]
    env = os.environ.copy()
    env["PYTHONPATH"] = str(repo_root)
    env["VIDSEARCH_CACHE"] = str(tmp_path / "cache")
    proc = subprocess.run(
        [sys.executable, str(script)],
        cwd=repo_root,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=60,
    )
    assert proc.returncode == 0, proc.stderr
    data = json.loads(proc.stdout)
    assert data["versions"]["torch"] == "2.5.0"
    assert data["devices"]["cuda"] is True
    assert "banner" not in proc.stdout


def test_real_cli_entrypoints_ignore_prebound_stdout(tmp_path):
    site = tmp_path / "site"
    site.mkdir()
    (site / "sitecustomize.py").write_text(
        "import builtins\nimport sys\nbuiltins._t0005_prebound_stdout = sys.stdout\n",
        encoding="utf-8",
    )
    (site / "torch.py").write_text(
        textwrap.dedent(
            """
            import builtins
            import os
            import sys
            from types import SimpleNamespace

            _prebound = getattr(builtins, "_t0005_prebound_stdout", None)
            if _prebound is not None:
                _prebound.write("torch-import-banner\\n")

            __version__ = "2.5.0"
            version = SimpleNamespace(cuda="12.4")

            class _Cuda:
                @staticmethod
                def is_available():
                    if _prebound is not None:
                        _prebound.write("torch-prebound-text\\n")
                        _prebound.buffer.write(b"torch-prebound-binary\\n")
                    print("torch-dunder-text", file=sys.__stdout__)
                    sys.__stdout__.buffer.write(b"torch-dunder-binary\\n")
                    os.write(1, b"torch-fd-binary\\n")
                    return True

                @staticmethod
                def get_device_name(index):
                    return "QA-GPU"

            cuda = _Cuda()

            class _Mps:
                @staticmethod
                def is_available():
                    return False

            class _Backends:
                mps = _Mps()

            backends = _Backends()
            """
        ).strip()
        + "\n",
        encoding="utf-8",
    )
    repo_root = Path(__file__).resolve().parents[1]
    console = Path(sys.executable).with_name("vidsearch.exe")
    if not console.is_file():
        console = Path(sys.executable).with_name("vidsearch")
    if not console.is_file():
        found = shutil.which("vidsearch")
        if not found:
            pytest.skip("vidsearch console script not installed")
        console = Path(found)
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join([str(site), str(repo_root)])
    env["VIDSEARCH_CACHE"] = str(tmp_path / "cache")
    env["PYTHONIOENCODING"] = "utf-8"
    commands = (
        [str(console), "doctor", "--json"],
        [sys.executable, "-m", "vidsearch", "doctor", "--json"],
    )
    for command in commands:
        proc = subprocess.run(
            command,
            cwd=repo_root,
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=60,
        )
        assert proc.returncode == 0, proc.stderr
        data = json.loads(proc.stdout)
        assert data["torch_status"] == "ok"
        assert data["versions"]["torch"] == "2.5.0"
        assert data["devices"]["cuda"] is True
        assert data["devices"]["cuda_device"] == "QA-GPU"
        assert "banner" not in proc.stdout


def test_doctor_json_preserves_prebuffered_stdout(tmp_path):
    script = tmp_path / "prebuffer_doctor.py"
    script.write_text(
        textwrap.dedent(
            """
            import sys

            from vidsearch import cli, doctor

            info = {
                "version": "test",
                "python": {"version": "3.11", "executable": sys.executable},
                "platform": "test",
                "torch": {"version": "2.5.0", "cuda_build": "12.4", "cuda": True,
                          "cuda_device": "FakeGPU", "mps": False},
                "ffmpeg": {"path": "/ffmpeg", "version": "7.1"},
                "extras": {name: False for name in doctor.EXTRAS},
                "cache": {"path": "/cache", "bytes": 0},
            }

            doctor.collect = lambda: info
            sys.stdout.write('{"pre": "x", "report":')
            cli.main(["doctor", "--json"])
            sys.stdout.write("}")
            """
        ).strip()
        + "\n",
        encoding="utf-8",
    )
    repo_root = Path(__file__).resolve().parents[1]
    env = os.environ.copy()
    env["PYTHONPATH"] = str(repo_root)
    env["VIDSEARCH_CACHE"] = str(tmp_path / "cache")
    proc = subprocess.run(
        [sys.executable, str(script)],
        cwd=repo_root,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=60,
    )
    assert proc.returncode == 0, proc.stderr
    data = json.loads(proc.stdout)
    assert data["pre"] == "x"
    assert data["report"]["schema_version"] == 1


@pytest.mark.parametrize("failure", ["bytesio", "textio"])
def test_doctor_json_degrades_when_stdout_wrapper_init_fails(failure, tmp_path):
    script = tmp_path / "initfail_doctor.py"
    script.write_text(
        textwrap.dedent(
            """
            import io
            import sys

            from vidsearch import cli, doctor

            orig = sys.stdout

            def boom(*args, **kwargs):
                raise OSError("simulated init failure")

            if sys.argv[1] == "bytesio":
                io.BytesIO = boom
            else:
                io.TextIOWrapper = boom

            info = {
                "version": "test",
                "python": {"version": "3.11", "executable": sys.executable},
                "platform": "test",
                "torch": {"version": "2.5.0", "cuda_build": "12.4", "cuda": True,
                          "cuda_device": "FakeGPU", "mps": False},
                "ffmpeg": {"path": "/ffmpeg", "version": "7.1"},
                "extras": {name: False for name in doctor.EXTRAS},
                "cache": {"path": "/cache", "bytes": 0},
            }

            def noisy():
                orig.write("orig-text-banner\\n")
                orig.buffer.write(b"orig-buffer-banner\\n")
                sys.__stdout__.write("dunder-text-banner\\n")
                sys.__stdout__.buffer.write(b"dunder-buffer-banner\\n")
                return info

            doctor.collect = noisy
            cli.main(["doctor", "--json"])
            if sys.stdout is not orig:
                raise SystemExit(17)
            """
        ).strip()
        + "\n",
        encoding="utf-8",
    )
    repo_root = Path(__file__).resolve().parents[1]
    env = os.environ.copy()
    env["PYTHONPATH"] = str(repo_root)
    env["VIDSEARCH_CACHE"] = str(tmp_path / "cache")
    proc = subprocess.run(
        [sys.executable, str(script), failure],
        cwd=repo_root,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=60,
    )
    assert proc.returncode == 0, proc.stderr
    data = json.loads(proc.stdout)
    assert data["schema_version"] == 1
    assert data["devices"]["cuda"] is True
    assert "banner" not in proc.stdout


def test_doctor_help_lists_json(capsys):
    with pytest.raises(SystemExit) as exc:
        cli.main(["doctor", "--help"])
    assert exc.value.code == 0
    assert "--json" in capsys.readouterr().out


def test_doctor_survives_undecodable_ffmpeg_in_both_modes(monkeypatch, capsys):
    def undecodable(cmd, **kwargs):
        raise UnicodeDecodeError("gbk", b"\xff", 0, 1, "invalid byte")

    monkeypatch.setattr(doctor.shutil, "which", lambda name: "/usr/bin/ffmpeg")
    monkeypatch.setattr(doctor.subprocess, "run", undecodable)
    cli.main(["doctor", "--json"])
    data = json.loads(capsys.readouterr().out)
    assert data["versions"]["ffmpeg"] is None

    cli.main(["doctor"])
    out = capsys.readouterr().out
    assert "ffmpeg" in out
    assert "found" in out


def test_python_m_doctor_json_runs_clean(tmp_path):
    env = os.environ.copy()
    env["VIDSEARCH_CACHE"] = str(tmp_path / "cache")
    env.pop("HF_HUB_CACHE", None)
    proc = subprocess.run(
        [sys.executable, "-m", "vidsearch", "doctor", "--json"],
        cwd=Path(__file__).resolve().parents[1],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0
    data = json.loads(proc.stdout)
    assert data["schema_version"] == 1
    assert data["torch_status"] in {"ok", "missing", "broken"}
    assert isinstance(data["devices"]["cuda"], bool)


# ---- module lookup ----


def test_has_module_asks_the_real_import_system_when_nothing_is_faked():
    assert doctor._has_module("this") is True  # stdlib module, found without being imported
    assert doctor._has_module("vidsearch_no_such_module") is False
