"""What to index and where it is stored."""

ORDER = 10


def register(index, search) -> None:
    index.add_argument("path", nargs="*",
                       help="video files, folders or glob patterns, e.g. clip.mp4 videos/ 'videos/**/*.mp4'")
    index.add_argument("--from-list", metavar="FILE",
                       help="also index the paths or globs listed in FILE, one per line ('-' reads stdin; "
                            "blank lines and # comments are ignored)")
    index.add_argument("-o", "--out", default=".vidsearch")

    search.add_argument("query", nargs="?")
    search.add_argument("--image", help="image file to search with instead of a text query")
    search.add_argument("--db", default=".vidsearch")
