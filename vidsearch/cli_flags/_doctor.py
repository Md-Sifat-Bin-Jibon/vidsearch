"""Flags for the `doctor` subcommand."""

ORDER = 90


def register(parser) -> None:
    parser.add_argument("--json", action="store_true", help="print a stable JSON object for scripting")
