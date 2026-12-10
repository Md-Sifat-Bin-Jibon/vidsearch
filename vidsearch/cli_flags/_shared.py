"""Helpers shared by the flag modules.

They live here rather than in ``vidsearch.cli`` so that a flag module can import them
without importing the CLI itself, which would be a circular import.
"""
import argparse


def offer(names):
    """Return a tab-completion callback that offers ``names``.

    ``names`` is read when the shell asks for completions, not when the parser is built,
    so plugins registered after import time are included.
    """
    return lambda **_: sorted(names)


def parse_time(value: str) -> float:
    """Accept seconds ('90.5'), mm:ss ('1:30') or hh:mm:ss ('1:02:05')."""
    parts = value.split(":")
    if len(parts) > 3:
        raise argparse.ArgumentTypeError(f"invalid time '{value}': use seconds, mm:ss or hh:mm:ss")
    try:
        nums = [float(p) for p in parts]
    except ValueError:
        raise argparse.ArgumentTypeError(f"invalid time '{value}': use seconds, mm:ss or hh:mm:ss") from None
    if any(n < 0 for n in nums):
        raise argparse.ArgumentTypeError(f"invalid time '{value}': times cannot be negative")
    h = nums[0] if len(nums) == 3 else 0.0
    m = nums[-2] if len(nums) >= 2 else 0.0
    return h * 3600 + m * 60 + nums[-1]
