"""Where downloaded models are kept. Applies to both commands."""

ORDER = 90

HELP = "where model downloads are stored (default: VIDSEARCH_CACHE or library cache)"


def register(index, search) -> None:
    index.add_argument("--cache-dir", help=HELP)
    search.add_argument("--cache-dir", help=HELP)
