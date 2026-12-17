"""Track and compare the settings used to produce visual index batches."""
import inspect
import math
from dataclasses import dataclass
from typing import Optional

from .registry import ENCODERS

_MODEL_OPTIONS = ("model", "pretrained")


def encoder_settings(name: str, options: dict) -> dict:
    """Resolve the encoder's model and weights without constructing it."""
    try:
        params = inspect.signature(ENCODERS[name]).parameters
    except (KeyError, TypeError, ValueError):
        params = {}
    settings = {"encoder": name}
    for key in _MODEL_OPTIONS:
        value = options.get(key, params[key].default if key in params else inspect.Parameter.empty)
        if value is None or isinstance(value, str):
            settings[key] = value
    return settings


@dataclass
class IndexConsistency:
    """Confirmed differences and any gaps in the available batch history."""

    mismatch: Optional[str] = None
    incomplete: bool = False
    invalid: bool = False
    count_error: str = ""

    def messages(self) -> list[str]:
        """Return the diagnostics to show in info and doctor."""
        messages = [self.mismatch] if self.mismatch else []
        if self.invalid:
            messages.append(f"Invalid batch metadata in config.json. {self.count_error}".rstrip())
        if self.incomplete:
            messages.append("Incomplete batch history. Settings for some frames are unknown.")
        return messages


def _valid_fps(fps) -> bool:
    return type(fps) is int and fps > 0 or type(fps) is float and math.isfinite(fps) and fps > 0


def _valid_frame_count(count: object) -> bool:
    return type(count) is int and count >= 0


def check_consistency(config: dict, frame_count: Optional[int] = None) -> IndexConsistency:
    """Compare known batch settings with each other and the current configuration."""
    saved_count = config.get("frame_count")
    if frame_count is None:
        frame_count = saved_count
    count_errors = []
    if any(count is not None and not _valid_frame_count(count) for count in (saved_count, frame_count)):
        count_errors.append("frame_count must be a non-negative integer.")
    if not _valid_frame_count(frame_count):
        frame_count = None
    batches = config.get("batches", [])
    if not isinstance(batches, list):
        return IndexConsistency(invalid=True, count_error=" ".join(count_errors))

    valid = []
    invalid = False
    for batch in batches:
        if (not isinstance(batch, dict)
                or not isinstance(batch.get("encoder"), str) or not batch["encoder"].strip()
                or not _valid_fps(batch.get("fps"))
                or not _valid_frame_count(batch.get("frame_count")) or batch["frame_count"] == 0
                or any(batch.get(key) is not None and not isinstance(batch[key], str) for key in _MODEL_OPTIONS)):
            invalid = True
        else:
            valid.append(batch)
    recorded = sum(batch["frame_count"] for batch in valid)
    if frame_count is not None and recorded > frame_count:
        count_errors.append(f"Batches record {recorded} frames, but the index reports {frame_count}.")
    invalid = invalid or bool(count_errors)
    count_error = " ".join(count_errors)
    incomplete = not invalid and (frame_count is None or recorded < frame_count)
    if not valid:
        return IndexConsistency(incomplete=incomplete, invalid=invalid, count_error=count_error)

    encoder, options, fps = config.get("encoder"), config.get("encoder_kw", {}), config.get("fps", 1.0)
    if isinstance(encoder, str) and encoder.strip() and isinstance(options, dict) and _valid_fps(fps):
        valid.append(dict(encoder_settings(encoder, options), fps=fps))
    else:
        invalid = True

    encoders = {batch["encoder"] for batch in valid}
    rates = {batch["fps"] for batch in valid}
    differences = []
    if len(encoders) > 1:
        differences.append(f"encoders differ ({', '.join(map(repr, sorted(encoders)))})")
    models = {}
    for batch in valid:
        for key in _MODEL_OPTIONS:
            if key in batch:
                models.setdefault((batch["encoder"], key), set()).add(repr(batch[key]))
    for (name, key), values in sorted(models.items()):
        if len(values) > 1:
            differences.append(f"encoder {name!r} {key} differs ({', '.join(sorted(values))})")
    if len(rates) > 1:
        differences.append(f"FPS differs ({', '.join(str(rate) for rate in sorted(rates))})")
    warning = f"Mixed index. {', '.join(differences)}." if differences else None
    return IndexConsistency(mismatch=warning, incomplete=incomplete, invalid=invalid, count_error=count_error)
