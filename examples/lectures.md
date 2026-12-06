# Tutorial: search a folder of lecture recordings

You have a folder of lecture videos — slides on screen, the instructor talking.
This walkthrough indexes one such folder and shows queries that work well for
lecture content, step by step.

## 1. Install vidsearch with speech and OCR support

Speech indexing uses Whisper (`faster-whisper`) and on-screen text uses EasyOCR.
Both are optional extras:

```bash
pip install "vidsearch[speech,ocr] @ git+https://github.com/Md-Sifat-Bin-Jibon/vidsearch"
```

## 2. Index the folder once, with everything on

```bash
vidsearch index ./lectures --transcribe --ocr
```

This single command builds three searchable channels per video:

| Channel | What it captures | Switch |
|---|---|---|
| visual | what the camera/screen looks like every second (`--fps`, default 1.0) | on by default |
| speech | what the instructor says, via Whisper | `--transcribe` |
| screen | slide titles, formulas, code and captions, via OCR | `--ocr` |

Useful knobs for lecture videos:

- `--whisper-model small` — better transcription for technical terms (tiny/base/small/medium/large-v3; default `base`).
- `--language en` — skip auto-detection if the lecture language is known (e.g. `bn` for Bangla).
- `--ocr-langs en,bn` — OCR languages when slides mix scripts.
- `--fps 0.5` — slide-heavy recordings change slowly; fewer frames still cover every slide and index faster.

Expect the first run to take a while: Whisper and EasyOCR download their models
once, then everything runs locally. Nothing is uploaded — the index lives in the
`.vidsearch` folder next to where you run the command (change it with `-o`).

## 3. Pick the right search mode

`vidsearch search` picks `hybrid` automatically when speech or on-screen text is
present (falling back to `visual` otherwise). You can always force one channel
with `--mode`:

| You want to find... | Mode | Query that works |
|---|---|---|
| where a term is **written on a slide** | `--mode text` | "gradient descent" |
| where the instructor **says something** | `--mode speech` | "assignment deadline is friday" |
| a **scene or visual object** | `--mode visual` | "a person writing on a whiteboard" |
| all of it at once | default | "overfitting" |

```bash
vidsearch search "gradient descent" --mode text
vidsearch search "reminder about the assignment deadline" --mode speech
vidsearch search "a whiteboard with equations" --mode visual
vidsearch search "overfitting"          # hybrid: slides + speech + frames
```

Hybrid blends the three channels: a spoken or on-screen phrase that contains your
words scores near 1.0, while visually similar frames top out lower — so exact
keyword hits from slides and speech naturally come first.

## 4. Narrow the results

Restrict hits to specific lectures by name or glob (repeat `--video` to allow several):

```bash
vidsearch search "overfitting" --video 'week03*'
vidsearch search "overfitting" --video 'week03*' --video 'week04*'
```

Ask for more hits with `-k 10`, and get a clickable report or real video clips:

```bash
vidsearch search "overfitting" -k 10 --html report.html   # thumbnails + timestamps
vidsearch search "overfitting" --export clips/            # saves a +/-3s clip per hit (needs ffmpeg)
```

## 5. Queries that work well on lecture recordings

Spoken-word queries (speech mode) — Whisper writes the transcript, so use
natural sentences:

- "the homework is due next wednesday"
- "this will be on the exam"
- "let's derive the update rule"
- "any questions so far"

On-screen-text queries (text mode) — OCR sees slide text, so use the words as
they appear on the slide:

- "linear regression"
- "cross entropy loss"
- "references"
- "week 5: convolutional networks"

Visual queries (visual mode) — describe what the frame looks like, not what it
means:

- "a presentation slide with a bar chart"
- "a whiteboard covered in handwriting"
- "a classroom with students"
- "a laptop showing code"

## 6. Search what you just watched

You can also search with an image — a photo of a slide works well as a query:

```bash
vidsearch search --image slide12.png
```

That finds the moments in your lectures whose frames look most like that slide.

## Where the index lives

Every command above reads the default `.vidsearch` database created in the
current directory. Point at another one with `--db`:

```bash
vidsearch search "overfitting" --db ./lectures/.vidsearch
```
