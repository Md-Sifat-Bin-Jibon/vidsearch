"""Flags for the `doctor` subcommand."""
import argparse


def register(parser: argparse.ArgumentParser) -> None:
    """Add doctor-only flags to its parser."""
    parser.add_argument("--json", action="store_true", help="print a stable JSON object for scripting")
