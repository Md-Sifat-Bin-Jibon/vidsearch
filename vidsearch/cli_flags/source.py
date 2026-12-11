"""What to index and where it is stored."""

ORDER = 10


def register(index, search) -> None:
    index.add_argument("path")
    index.add_argument("-o", "--out", default=".vidsearch")
    index.add_argument("--exclude", action="append", metavar="GLOB",
                       help="skip videos matching this name or glob, e.g. 'sample*' or '*_raw.mp4' (repeat)")

    search.add_argument("query", nargs="?")
    search.add_argument("--image", help="image file to search with instead of a text query")
    search.add_argument("--db", default=".vidsearch")
