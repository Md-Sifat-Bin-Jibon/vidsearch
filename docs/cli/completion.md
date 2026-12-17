# Shell completion

Tab completion for subcommands, flags and values such as `--index`, `--extractor`, `--encoder`, `--device`, `--whisper-model` and `--mode` comes from [argcomplete](https://github.com/kislyuk/argcomplete). Install the `completion` extra:

```sh
pip install "vidsearch[completion]"
```

Then add one line to your shell's startup file and open a new shell.

bash (`~/.bashrc`) or zsh (`~/.zshrc`):

```sh
eval "$(register-python-argcomplete vidsearch)"
```

fish (`~/.config/fish/config.fish`):

```fish
register-python-argcomplete --shell fish vidsearch | source
```

PowerShell (`$PROFILE`):

```powershell
register-python-argcomplete --shell powershell vidsearch | Out-String | Invoke-Expression
```

- In zsh, run `autoload -U compinit && compinit` before the `eval` line if your configuration does not already do it.
- `vidsearch search --video <Tab>` offers the names of the videos in the index given by `--db` (default `.vidsearch`). Put `--db` before `--video` so completion knows which index to read. Only the index metadata is read, so no model is loaded and completion stays instant.
- Completion works for the `vidsearch` command; `python -m vidsearch` is not completed.
- Without the extra, `vidsearch` behaves exactly as before.