"""Previewing an index run without doing it."""

ORDER = 65


def register(index, search) -> None:
    index.add_argument("--dry-run", action="store_true",
                       help="list the videos that would be indexed, with an estimated frame count, and the ones "
                            "--incremental would skip; loads no model and writes nothing to --out")
