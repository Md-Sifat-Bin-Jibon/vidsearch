"""Command-line flags, one module per feature.

Every module in this package defines::

    ORDER = 30                       # where its flags appear in --help
    def register(index, search):     # argparse parsers for `vidsearch index` / `search`
        ...

``register_all`` imports each module and calls it in ``ORDER`` order, so adding a flag
means editing (or adding) one small file instead of a shared block in ``cli.py``.
Two features added at the same time no longer collide in git.
"""
import importlib
import pkgutil

__all__ = ["register_all", "flag_modules"]


def flag_modules():
    """Import every flag module in this package and return them in ``ORDER`` order."""
    mods = []
    for info in pkgutil.iter_modules(__path__):
        if info.name.startswith("_"):
            continue
        mod = importlib.import_module(f"{__name__}.{info.name}")
        if hasattr(mod, "register"):
            mods.append(mod)
    return sorted(mods, key=lambda m: (getattr(m, "ORDER", 100), m.__name__))


def register_all(index, search) -> None:
    """Add every feature's flags to the ``index`` and ``search`` parsers."""
    for mod in flag_modules():
        mod.register(index, search)
