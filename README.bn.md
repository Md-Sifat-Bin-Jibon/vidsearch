<p align="center"><a href="README.md">English</a> | <b>বাংলা</b></p>

<h1 align="center">🎬 VidSearch</h1>
<p align="center"><b>সহজ ইংরেজিতে লিখে ভিডিওর ভেতরে খুঁজুন।</b><br>
<code>"person in a red shirt"</code> → <code>2:31</code></p>

<p align="center">
<img src="https://img.shields.io/badge/license-MIT-blue">
<img src="https://img.shields.io/badge/python-3.9+-green">
<img src="https://img.shields.io/badge/PRs-welcome-brightgreen">
<a href="https://github.com/sponsors/Md-Sifat-Bin-Jibon"><img src="https://img.shields.io/badge/sponsor-%E2%9D%A4-ea4aaa?logo=githubsponsors"></a>
</p>

<p align="center">
<a href="https://colab.research.google.com/github/Md-Sifat-Bin-Jibon/vidsearch/blob/main/examples/tutorial.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"></a>
</p>

<p align="center"><img src="docs/demo.gif" alt="VidSearch ডেমো: ভিডিওতে যা দেখা যায়, যা বলা হয় এবং স্ক্রিনে যা দেখানো হয় তা খোঁজা" width="800"></p>

## ⚡ দ্রুত শুরু (Quickstart)
```bash
pip install git+https://github.com/Md-Sifat-Bin-Jibon/vidsearch
# প্রথম PyPI রিলিজের পর: pip install vidsearch
vidsearch index ./my_videos          # ফাইল বা ফোল্ডার
vidsearch index ./my_videos --device cuda   # এনকোডারের ডিভাইস ঠিক করুন: cpu | cuda | mps (ডিফল্ট: স্বয়ংক্রিয়)
vidsearch search "dog jumping into a pool"
vidsearch search "dog jumping into a pool" --video 'beach*'   # শুধু মিলে যাওয়া ভিডিওতে খুঁজুন (নাম বা glob, একাধিকবার দেওয়া যায়)
vidsearch search "dog jumping into a pool" --export clips/   # প্রতিটি ফলাফলের +/-3 সেকেন্ডের ক্লিপ সেভ করুন (ffmpeg লাগবে)
vidsearch search --image photo.jpg        # ছবি দিয়ে সবচেয়ে কাছের মুহূর্ত খুঁজুন
vidsearch search "dog" --html report.html # থাম্বনেইলসহ ফলাফল এক্সপোর্ট করুন
vidsearch info                            # ইনডেক্সে কী আছে দেখুন (এনকোডার, ফ্রেম, ভিডিও, ...)
```
> `vidsearch` কমান্ড না পাওয়া গেলে তার বদলে `python -m vidsearch` ব্যবহার করুন।
```
    0:42  0.183  /videos/summer.mp4
    3:15  0.171  /videos/party.mp4
```

### 🗣 যা বলা হয়, তাও খুঁজুন
```bash
pip install "vidsearch[speech]"
vidsearch index ./my_videos --transcribe
vidsearch search "nine billion dollars"            # হাইব্রিড: ভিজ্যুয়াল + কথা
vidsearch search "nine billion dollars" --mode speech
```

### 🔤 স্ক্রিনের লেখা খুঁজুন (ক্যাপশন, স্লাইড, টাইটেল)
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
আপনার ভিডিও ফোল্ডারটি `/videos`-এ মাউন্ট করুন এবং ইনডেক্স একটি মাউন্ট করা ফোল্ডারে রাখুন, যাতে এক রান থেকে আরেক রানে ইনডেক্স থেকে যায়। ইমেজটি শুধু CPU-র জন্য (CUDA wheel নেই); GPU ব্যবহার করতে চাইলে বদলে CUDA torch wheel ইনস্টল করুন।

### Python
```python
from vidsearch import VidSearch
vs = VidSearch()
vs.add_path("clip.mp4")
print(vs.search("sunset over the ocean"))
```

## 🧠 কীভাবে কাজ করে
```
video ─► frames (1 fps) ─► SigLIP image vectors ─► index
query ─► SigLIP text vector ─────────────────────► nearest frames ─► timestamps
```

## 🧩 প্লাগইন আর্কিটেকচার
| উপাদান | বিল্ট-ইন | আপনারটি যোগ করুন |
|---|---|---|
| Encoder | `siglip` | `vidsearch/encoders/` |
| Index | `numpy`, `faiss`, `chroma` | `vidsearch/indexes/` |
| Extractor | `fixed_fps`, `pyav` | `vidsearch/extractors/` |

কম ফ্রেম নিয়ে (sparse) স্যাম্পলিংয়ের জন্য `pip install ".[pyav]"` ইনস্টল করে চালান
`vidsearch index video.mp4 --extractor pyav --fps 1`। প্রতিটি ইন্টারভালের পরের প্রথম ফ্রেমটি নেওয়া হয়
এবং প্রথম ফ্রেমের সাপেক্ষে সেটির presentation time জানানো হয়। একটি ফ্রেম একাধিক স্যাম্পল সময়ের ওপর
পড়লে সেটি একবারই দেওয়া হয়। এক্সট্র্যাক্টরটি MPEG-TS ক্রমানুসারে ডিকোড করে এবং MP4/MOV ফাইলে
কীফ্রেম ইন্টারভাল পেরিয়ে সিক (seek) করতে পারে।

## 🗺️ রোডম্যাপ
- [ ] সিন-চেঞ্জ ভিত্তিক ফ্রেম এক্সট্র্যাকশন
- [x] Whisper ট্রান্সক্রিপ্ট সার্চ (হাইব্রিড)
- [x] Gradio ওয়েব UI + Hugging Face Space
- [ ] YouTube URL সোর্স
- [ ] বহুভাষিক কোয়েরি (বাংলা, হিন্দি, …)
- [ ] উদাহরণ ছবি দিয়ে সার্চ
- [ ] Chroma / Qdrant / LanceDB ব্যাকএন্ড
- [ ] বেঞ্চমার্ক (CPU বনাম GPU)

## ❓ সচরাচর জিজ্ঞাসা (FAQ)

<details>
<summary><b>এটি কি আমার GPU ব্যবহার করে?</b></summary>

হ্যাঁ, স্বয়ংক্রিয়ভাবে। Torch CUDA শনাক্ত করে এবং GPU থাকলে SigLIP এনকোডার GPU-তে চলে, না থাকলে CPU-তে ফিরে যায়। ইনডেক্স করার গতি আপনার ডিভাইসের ওপর নির্ভর করে: আধুনিক GPU-তে মোটামুটি রিয়েল-টাইম, আর CPU-তে অনেক ধীর (সেকেন্ডে কয়েকটি ফ্রেম)। শুধু CPU-র মেশিনে কম `--fps` (যেমন `0.5`) বা ছোট `--model` ব্যবহার করে দেখতে পারেন।
</details>

<details>
<summary><b>মডেলটি কতটা বড়?</b></summary>

ডিফল্ট এনকোডার SigLIP ViT-B-16, চেকপয়েন্ট হিসেবে কয়েকশো MB। এটি একবার Hugging Face থেকে আপনার লোকাল HF cache-এ ডাউনলোড হয়, তারপর প্রতিবার সেটিই ব্যবহার হয়। বড় `--model` (যেমন `ViT-SO400M-14-SigLIP-384`) বেশি নির্ভুল, কিন্তু উল্লেখযোগ্যভাবে বড় ও ধীর।
</details>

<details>
<summary><b>এটি কি অফলাইনে কাজ করে?</b></summary>

হ্যাঁ, প্রথমবার মডেল ডাউনলোডের পর। ইনডেক্স করা ও সার্চ করা সবই লোকাল কাজ; নেটওয়ার্ক লাগে শুধু মডেল চেকপয়েন্ট আনতে (এবং `--transcribe`/`--ocr` চালু করলে Whisper/EasyOCR মডেল আনতে), যা পরে ক্যাশে থাকে। পুরো পাইপলাইনে কোনো টেলিমেট্রি নেই।
</details>

<details>
<summary><b>আমার ভিডিও কি আমার মেশিনের বাইরে যায়?</b></summary>

না। ফ্রেম, ট্রান্সক্রিপ্ট এবং ইনডেক্স কখনোই আপনার মেশিনের বাইরে যায় না — কোনো আপলোড ধাপ বা ক্লাউড সার্ভিস নেই। সেভ করা ইনডেক্স আপনার বেছে নেওয়া ফোল্ডারে (ডিফল্ট `.vidsearch`) সাধারণ `.npy` + JSON ফাইল (বা লোকাল Chroma/Faiss স্টোর) হিসেবে থাকে।
</details>

<details>
<summary><b>ইনডেক্স কোথায় রাখব? সরানো যায় কি?</b></summary>

নিজের নিয়ন্ত্রণে থাকা কোনো ফোল্ডারে রাখুন (`-o /some/path`)। যে অপারেটিং সিস্টেমে বানিয়েছেন, একই OS-এর এক মেশিন থেকে আরেক মেশিনে ইনডেক্স সরানো যায় — ফোল্ডারটি কপি করে `--db`-তে তার পাথ দিন, অথবা Python-এ `VidSearch.load(path)` দিয়ে খুলুন। Docker-এ এটিকে ভলিউম হিসেবে মাউন্ট করুন, যাতে এক রান থেকে আরেক রানে থেকে যায়।
</details>

<details>
<summary><b>আমার স্কোর এত কম কেন?</b></summary>

SigLIP-এর ছবি-টেক্সট কোসাইন সিমিলারিটি ছোট স্কেলে থাকে: মোটামুটি 0.10–0.30 মানে নির্ভরযোগ্য মিল, আর সম্পর্কহীন ফ্রেম থাকে 0.00–0.05-এর কাছাকাছি। 0.9+ স্কোর আশা না করে সেরা ফলাফলগুলোকে নিজেদের মধ্যে তুলনা করুন। সবকিছু দুর্বল মনে হলে কোয়েরি অন্যভাবে লিখুন, `--fps` বাড়ান, বা বড় `--model` ব্যবহার করুন।
</details>

## 🤝 অবদান রাখা (Contributing)
নতুন? একটি [`good first issue`](../../issues?q=label%3A%22good+first+issue%22) বেছে নিন। দেখুন [CONTRIBUTING.md](CONTRIBUTING.md) এবং [AGENTS.md](AGENTS.md) (কোডের মান ও নিরাপত্তার নিয়ম)।

## 💖 স্পনসর
VidSearch বিনামূল্যে ও ওপেন সোর্স। এটি আপনার সময় বাঁচালে, বা আপনার কোম্পানি এর ওপর ভর করে কিছু বানালে, অনুগ্রহ করে **[স্পনসর](https://github.com/sponsors/Md-Sifat-Bin-Jibon)** করার কথা ভাবুন। এটি GPU সময়, নতুন ফিচার ও রক্ষণাবেক্ষণের খরচ জোগায়।

| টিয়ার | সুবিধা |
|---|---|
| ☕ Supporter ($5/mo) | স্পনসর ব্যাজ + রিলিজ নোটে ধন্যবাদ |
| 🚀 Backer ($25/mo) | এই README-তে আপনার নাম/লোগো |
| 🏢 Company ($100/mo) | একদম ওপরে লোগো + ফিচার রিকোয়েস্টে অগ্রাধিকার |
| 💎 Partner ($500/mo) | মাসিক কল + ইন্টিগ্রেশনে সাহায্য |

<!-- sponsors -->_প্রথম স্পনসর হোন!_<!-- /sponsors -->

## 📄 লাইসেন্স
MIT © [FluvoSoft](https://www.fluvosoft.com)
