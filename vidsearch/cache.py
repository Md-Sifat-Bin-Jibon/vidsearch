import os
from typing import Optional


def cache_dir(name: str, explicit: Optional[str] = None) -> Optional[str]:
    root = explicit or os.environ.get("VIDSEARCH_CACHE")
    if not root:
        return None
    return os.path.join(os.path.expanduser(root), name)
