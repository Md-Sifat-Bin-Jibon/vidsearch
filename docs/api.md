# Python API

Import the public class with `from vidsearch import VidSearch`. Use `add_video`, `add_path` or `add_videos` (a list of files, e.g. from `vidsearch.sources.expand_inputs`) to populate the index, `search` or `search_image` to find matches, and `save` / `load` to keep the index between sessions.

::: vidsearch.core.VidSearch
    options:
      members:
        - add_video
        - add_path
        - add_videos
        - search
        - search_image
        - save
        - load

## Logging

VidSearch logs through the standard `vidsearch` logger. It does not print and, like any library, it does not configure logging, so nothing is shown until your program does. To see progress messages like `indexed 120 frames from lecture.mp4`, and warnings such as a file that was skipped or only partly indexed, enable logging:

```python
import logging

logging.basicConfig(level=logging.INFO)
```

Use `level=logging.WARNING` to see only the warnings. The command line shows all of these messages by default and hides everything but warnings with `--quiet`.

## Plugins

Supported extension points use the registry to select named implementations. Follow the repository's [contributing guide](https://github.com/Md-Sifat-Bin-Jibon/vidsearch/blob/main/CONTRIBUTING.md) to add a plugin, including registering it and testing it with offline fixtures.

::: vidsearch.registry
