"""What to index and where it is stored."""

ORDER = 10


def register(index, search) -> None:
    index.add_argument("path")
    index.add_argument("-o", "--out", default=".vidsearch")

    search.add_argument("query", nargs="?")
    search.add_argument("--image", help="image file to search with instead of a text query")
    search.add_argument("--db", default=".vidsearch")
