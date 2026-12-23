# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Changed

- `vidsearch search` exits `1` when it finds no matches and `2` on a usage or runtime error, instead of `0` and `1`. Scripts that treated any non-zero exit as an error should check for `2` ([#175](https://github.com/Md-Sifat-Bin-Jibon/vidsearch/issues/175))

## [0.2.0] - 2026-12-02

### Added

- Speech search with Whisper (`--transcribe`, `--whisper-model`, `--language`) ([#27](https://github.com/Md-Sifat-Bin-Jibon/vidsearch/pull/27))
- On-screen text search with OCR (`--ocr`, `--ocr-langs`, `--ocr-every`) ([#28](https://github.com/Md-Sifat-Bin-Jibon/vidsearch/pull/28))
- Search by image with `vidsearch search --image photo.jpg` ([#14](https://github.com/Md-Sifat-Bin-Jibon/vidsearch/pull/14))
- Colab tutorial notebook with an "Open in Colab" badge ([#13](https://github.com/Md-Sifat-Bin-Jibon/vidsearch/pull/13))
- `--model` / `--pretrained` flags to select larger, more accurate SigLIP models
- `--mode auto|visual|speech|text|hybrid` to choose the search signal
- Demo GIF in the README ([#30](https://github.com/Md-Sifat-Bin-Jibon/vidsearch/pull/30))

### Changed

- Searches combine visual, speech and on-screen text signals by default; exact spoken or on-screen matches rank first
- Clearer CLI feedback: missing-file and missing-index errors, relevance bars, short filenames and quieter Hugging Face logs
- `python -m vidsearch` now works as an alternative entry point
- Bangla-safe tokenizer for speech and on-screen text search
- `AGENTS.md` documents code quality and security rules for contributors
- `main` is protected: pull requests need review and passing CI

### Fixed

- Audio is decoded with PyAV directly, fixing a crash with newer PyAV versions

## [0.1.0] - 2026-11-29

### Added

- Natural-language search inside videos using SigLIP image and text embeddings
- Frame extraction at a fixed frame rate with the `fixed_fps` extractor
- NumPy and FAISS vector index backends
- Plugin registries for encoders, indexes and extractors
- Command-line interface with `vidsearch index` and `vidsearch search`
- Python API through `VidSearch.add_path()` and `VidSearch.search()`

[Unreleased]: https://github.com/Md-Sifat-Bin-Jibon/vidsearch/compare/v0.2.0...HEAD
[0.2.0]: https://github.com/Md-Sifat-Bin-Jibon/vidsearch/releases/tag/v0.2.0
[0.1.0]: https://github.com/Md-Sifat-Bin-Jibon/vidsearch/commit/7066ad5bc498db1db2ff10f66aeb6ab0f8d57931
