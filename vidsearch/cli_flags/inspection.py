"""Flags for index inspection and environment diagnostics."""
from argparse import ArgumentParser


def register_inspection(info: ArgumentParser, doctor: ArgumentParser) -> None:
    """Let both commands select an index, with an optional check in doctor."""
    info.add_argument("--db", default=".vidsearch")
    doctor.add_argument("--db", metavar="INDEX", help="check this index instead of the local .vidsearch index")
