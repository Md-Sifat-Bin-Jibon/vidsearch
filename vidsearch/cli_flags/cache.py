"""Where downloaded models are kept, and whether they may be downloaded. Applies to both commands."""

ORDER = 90

HELP = "where model downloads are stored (default: VIDSEARCH_CACHE or library cache)"
OFFLINE_HELP = "never download: fail clearly if a model is not cached yet"


def register(index, search) -> None:
    index.add_argument("--cache-dir", help=HELP)
    search.add_argument("--cache-dir", help=HELP)
    index.add_argument("--offline", action="store_true", help=OFFLINE_HELP)
    search.add_argument("--offline", action="store_true", help=OFFLINE_HELP)
