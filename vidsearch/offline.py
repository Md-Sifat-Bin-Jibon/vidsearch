"""Offline mode: keep VidSearch off the network and explain clearly when a model is not cached yet."""
import os
import sys
from typing import Optional

# Values huggingface_hub treats as "true" for its environment variables.
_TRUE = {"1", "ON", "YES", "TRUE"}
_VARIABLES = ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE")

# huggingface_hub raises these when a file is not in the local cache and the network is off.
_ERROR_NAMES = {"LocalEntryNotFoundError", "OfflineModeIsEnabled"}
# Lower-case fragments of the messages open_clip, transformers and EasyOCR wrap those errors in.
_HINTS = (
    "cannot find the requested files in the local cache",
    "outgoing traffic has been disabled",
    "couldn't connect to",
    "downloads disabled",
)


def is_offline() -> bool:
    """True if offline mode is on, through --offline or through either Hugging Face environment variable."""
    return any(os.environ.get(name, "").upper() in _TRUE for name in _VARIABLES)


def enable_offline() -> None:
    """Switch the Hugging Face libraries to offline mode.

    huggingface_hub reads these variables once, when it is imported, so call this before any model is loaded.
    If it was already imported, its constant is patched as well.
    """
    for name in _VARIABLES:
        os.environ[name] = "1"
    constants = getattr(sys.modules.get("huggingface_hub"), "constants", None)
    if constants is not None:
        constants.HF_HUB_OFFLINE = True


def is_missing_model_error(exc: Optional[BaseException]) -> bool:
    """True if `exc`, or any error it was raised from, means 'this file is not in the local cache'."""
    seen = set()
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        text = str(exc).lower()
        if type(exc).__name__ in _ERROR_NAMES or any(hint in text for hint in _HINTS):
            return True
        exc = exc.__cause__ or exc.__context__
    return False


def missing_model_exit(exc: BaseException) -> SystemExit:
    """A clear exit for a model that is not cached yet, keeping the first line of the real error."""
    detail = next((line.strip() for line in str(exc).splitlines() if line.strip()), type(exc).__name__)
    if len(detail) > 220:
        detail = detail[:217].rsplit(" ", 1)[0] + "..."
    return SystemExit(
        "Offline mode: a model this command needs is not in the local cache, so nothing was downloaded.\n"
        f"  {detail}\n"
        "To cache it, run the same command once with network access and without --offline "
        "(and with HF_HUB_OFFLINE unset)."
    )
