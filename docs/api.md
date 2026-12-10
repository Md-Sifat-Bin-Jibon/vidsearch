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

## Plugins

Supported extension points use the registry to select named implementations. Follow the repository's [contributing guide](https://github.com/Md-Sifat-Bin-Jibon/vidsearch/blob/main/CONTRIBUTING.md) to add a plugin, including registering it and testing it with offline fixtures.

::: vidsearch.registry
