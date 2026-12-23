"""Opt-in CLI defaults. Never turn project file contents into command-line tokens."""
import argparse
import math
import os
import re
import sys
from pathlib import Path
from typing import Optional


def configurable(parser: argparse.ArgumentParser, flag: str, *, default, allowed=None, **kwargs) -> argparse.Action:
    """Keep the built-in fallback separate so even an explicit CLI default wins."""
    action = parser.add_argument(flag, default=argparse.SUPPRESS, **kwargs)
    if not hasattr(parser, "config_flags"):
        parser.config_flags = {}  # type: ignore[attr-defined]  # argparse carries our own table
    parser.config_flags[action.dest] = (  # type: ignore[attr-defined]
        default, allowed if allowed is not None else action.choices,
    )
    return action


def _user_config() -> Path:
    root = os.getenv("XDG_CONFIG_HOME")
    if not root and sys.platform == "win32":
        root = os.getenv("APPDATA")
    return (Path(root) if root else Path.home() / ".config") / "vidsearch" / "config.toml"


def _read(path: Path) -> dict:
    if sys.version_info >= (3, 11):
        import tomllib
    else:
        import tomli as tomllib

    try:
        text = path.read_text(encoding="utf-8")
        return tomllib.loads(text)
    except tomllib.TOMLDecodeError as exc:
        # Older tomllib/tomli versions only expose the line in the message.
        match = re.search(r"at line (\d+)", str(exc))
        lines = text.split("\n")
        # At EOF a missing value or unclosed array may end in blank lines.
        line = lines[int(match[1]) - 1] if match else next(
            (line for line in reversed(lines) if "=" in line and not line.lstrip().startswith("#")),
            text.rstrip().split("\n")[-1],
        )
        key = line.partition("=")[0].strip()
        raise SystemExit(f"{path}: {key or 'TOML'}: {exc}") from None
    except (OSError, UnicodeError) as exc:
        raise SystemExit(f"{path}: {exc}") from None


def _validate(value, spec, source: str, *, env=False):
    default, choices = spec
    kind = type(default)
    if kind in (int, float):
        try:
            if not env and not (type(value) is kind or (kind is float and type(value) is int)):
                raise ValueError
            value = kind(value)
            if value <= 0 or (kind is float and not math.isfinite(value)):
                raise ValueError
        except (ValueError, OverflowError):
            raise SystemExit(f"{source}: expected a positive {kind.__name__}") from None
    elif not isinstance(value, str) or value not in choices:
        raise SystemExit(f"{source}: expected one of {', '.join(sorted(choices))}")
    return value


def apply_defaults(args: argparse.Namespace, **parsers: argparse.ArgumentParser) -> Optional[Path]:
    """Check the whole file, then fill only missing flags of the selected command."""
    local = Path.cwd() / ".vidsearch.toml"
    path: Optional[Path] = local
    if not local.is_file():
        user_path = _user_config()
        path = user_path if user_path.is_file() else None
    config = _read(path) if path is not None else {}
    for section, values in config.items():
        if section not in parsers or not isinstance(values, dict):
            raise SystemExit(f"{path}: {section}: expected an [index] or [search] table")
        flags = parsers[section].config_flags  # type: ignore[attr-defined]
        for key, value in values.items():
            if key not in flags:
                raise SystemExit(f"{path}: {section}.{key}: unknown setting")
            values[key] = _validate(value, flags[key], f"{path}: {section}.{key}")

    if args.cmd in parsers:
        for key, spec in parsers[args.cmd].config_flags.items():  # type: ignore[attr-defined]
            if hasattr(args, key):
                continue
            env = f"VIDSEARCH_{args.cmd}_{key}".upper()
            value = config.get(args.cmd, {}).get(key, spec[0])
            if env in os.environ:
                value = _validate(os.environ[env], spec, env, env=True)
            setattr(args, key, value)
    return path
