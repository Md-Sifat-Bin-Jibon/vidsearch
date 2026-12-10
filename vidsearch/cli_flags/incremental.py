"""Reusing an existing index instead of rebuilding it."""

ORDER = 60


def register(index, search) -> None:
    index.add_argument("--incremental", action="store_true",
                       help="if an index already exists in --out, load it and skip videos that are "
                            "already indexed and unchanged (new/changed files are appended)")
    index.add_argument("--resume", action="store_true",
                       help="continue an interrupted run: like --incremental, plus the index is "
                            "written back to --out after every video so a killed run only loses "
                            "the file that was being processed")
