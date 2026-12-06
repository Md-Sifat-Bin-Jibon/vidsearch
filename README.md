<h1 align="center">🎬 VidSearch</h1>
<p align="center"><b>Search inside videos with plain English.</b><br>
<code>"person in a red shirt"</code> → <code>2:31</code></p>

<p align="center">
<img src="https://img.shields.io/badge/license-MIT-blue">
<img src="https://img.shields.io/badge/python-3.9+-green">
<img src="https://img.shields.io/badge/PRs-welcome-brightgreen">
<a href="https://github.com/sponsors/Md-Sifat-Bin-Jibon"><img src="https://img.shields.io/badge/sponsor-%E2%9D%A4-ea4aaa?logo=githubsponsors"></a>
<a href="https://codecov.io/gh/Md-Sifat-Bin-Jibon/vidsearch"><img src="https://codecov.io/gh/Md-Sifat-Bin-Jibon/vidsearch/branch/main/graph/badge.svg" alt="coverage"></a>
</p>

<p align="center">
<a href="https://colab.research.google.com/github/Md-Sifat-Bin-Jibon/vidsearch/blob/main/examples/tutorial.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"></a>
</p>

<p align="center"><img src="docs/demo.gif" alt="VidSearch demo: searching what is seen, said and shown on screen" width="800"></p>

## ⚡ Quickstart
```bash
pip install git+https://github.com/Md-Sifat-Bin-Jibon/vidsearch
# after the first PyPI release: pip install vidsearch
vidsearch index ./my_videos          # file or folder
vidsearch search "dog jumping into a pool"
vidsearch search "dog jumping into a pool" --video 'beach*'   # restrict results to matching videos (name or glob, repeatable)
vidsearch search "dog jumping into a pool" --export clips/   # save a +/-3s clip per hit (needs ffmpeg)
vidsearch search --image photo.jpg        # find closest moments by image
vidsearch search "dog" --html report.html # export results with thumbnails
```
> If `vidsearch` isn't found, use `python -m vidsearch` instead.
```
    0:42  0.183  /videos/summer.mp4
    3:15  0.171  /videos/party.mp4
```

### 🗣 Search what's said, too
```bash
pip install "vidsearch[speech]"
vidsearch index ./my_videos --transcribe
vidsearch search "nine billion dollars"            # hybrid: visuals + speech
vidsearch search "nine billion dollars" --mode speech
```

### 🔤 Search on-screen text (captions, slides, titles)
```bash
pip install "vidsearch[ocr]"
vidsearch index ./my_videos --ocr --ocr-langs en,bn
vidsearch search "9 billion" --mode text
```

### Docker (CPU)
```bash
docker build -t vidsearch .
docker run --rm -v "$PWD/videos:/videos" -v "$PWD/index:/index" vidsearch index /videos -o /index
docker run --rm -v "$PWD/videos:/videos" -v "$PWD/index:/index" vidsearch search "dog jumping into a pool" --db /index
```
Mount your video folder at `/videos` and keep the index in a mounted folder so it survives between runs. The image is CPU-only (no CUDA wheels); for GPU use, install the CUDA torch wheels instead.

### Python
```python
from vidsearch import VidSearch
vs = VidSearch()
vs.add_path("clip.mp4")
print(vs.search("sunset over the ocean"))
```

## 🧠 How it works
```
video ─► frames (1 fps) ─► SigLIP image vectors ─► index
query ─► SigLIP text vector ─────────────────────► nearest frames ─► timestamps
```

## 🧩 Plugin architecture
| Component | Built-in | Add yours in |
|---|---|---|
| Encoder | `siglip` | `vidsearch/encoders/` |
| Index | `numpy`, `faiss`, `chroma` | `vidsearch/indexes/` |
| Extractor | `fixed_fps`, `pyav` | `vidsearch/extractors/` |

For sparse sampling, install `pip install ".[pyav]"` and run
`vidsearch index video.mp4 --extractor pyav --fps 1`. Samples use the first frame
at or after each interval and report its presentation time relative to the first frame.
If a frame spans several sample times, it is emitted once. The extractor decodes
MPEG-TS sequentially and can seek across keyframe intervals in MP4/MOV files.

## 🗺️ Roadmap
- [ ] Scene-change frame extraction
- [x] Whisper transcript search (hybrid)
- [x] Gradio web UI + Hugging Face Space
- [ ] YouTube URL source
- [ ] Multilingual queries (Bangla, Hindi, …)
- [ ] Search by example image
- [ ] Chroma / Qdrant / LanceDB backends
- [ ] Benchmarks (CPU vs GPU)

## 🤝 Contributing
New here? Grab a [`good first issue`](../../issues?q=label%3A%22good+first+issue%22). See [CONTRIBUTING.md](CONTRIBUTING.md) and [AGENTS.md](AGENTS.md) (code quality & security rules).

## 💖 Sponsors
VidSearch is free and open source. If it saves you time, or your company builds on it, please consider **[sponsoring](https://github.com/sponsors/Md-Sifat-Bin-Jibon)**. It funds GPU time, new features and maintenance.

| Tier | Perk |
|---|---|
| ☕ Supporter ($5/mo) | Sponsor badge + thanks in release notes |
| 🚀 Backer ($25/mo) | Your name/logo in this README |
| 🏢 Company ($100/mo) | Logo at the top + priority on feature requests |
| 💎 Partner ($500/mo) | Monthly call + integration help |

<!-- sponsors -->_Be the first sponsor!_<!-- /sponsors -->

## 📄 License
MIT © [FluvoSoft](https://www.fluvosoft.com)
