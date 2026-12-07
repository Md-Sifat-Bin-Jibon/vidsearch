# How it works

VidSearch indexes videos into a vector store plus two text stores, then answers
natural-language queries against all of them. This page walks through the
pipeline stage by stage and explains how the pieces rank against each other.

## The pipeline at a glance

Indexing turns one video into three kinds of searchable data:

```text
 video file
     |
     |---> extractor (fixed_fps / pyav) ---> frames: (t, PIL.Image)
     |                                         |
     |                                         v
     |                                    encoder (SigLIP) ---> vectors
     |                                         |
     |                                         v
     |                                    index (numpy / faiss / chroma)
     |                                    + metas {video, t}
     |
     |---> whisper (optional, --transcribe) ---> speech segments
     |                                          {video, t, end, text}
     |
     `---> easyocr (optional, --ocr) ---> on-screen text segments
           every --ocr-every seconds      {video, t, end, text}
           watermark words dropped
```

Searching runs the query through the same stores and merges the hits:

```text
 query text ------------------> encoder (SigLIP) ---> query vector
      |                                              |
      |                                              v
      |                                    index.search(q, k*5) ---> visual hits
      |
      |---> transcript.search (keywords) ---> speech hits
      `---> screen_text.search (keywords) ---> screen hits
                        |
                        v
        hybrid ranking (mode=auto picks this when any text store is non-empty):
          visual cosine scores rescaled so the best frame scores 0.8
          speech / screen keyword scores go up to 1.0
          hits from the same video within 3 seconds are merged, best kept
                        |
                        v
        top-k results: {score, video, t, time, source, [text]}
```

## Indexing: extract, encode, index

1. **Extract.** The `fixed_fps` extractor (OpenCV) yields one frame per second
   by default (`--fps`); the `pyav` extractor (optional `vidsearch[pyav]`
   extra) samples timestamps with PyAV instead, and the `keyframes` extractor
   (same extra) decodes only keyframes for faster indexing. The `scene` extractor
   (optional `vidsearch[scene]` extra) detects cuts with PySceneDetect and keeps
   the middle frame of each scene. Each frame carries its timestamp `t`.
2. **Encode.** SigLIP (via `open_clip`) embeds frames in batches of 32 into
   normalized vectors. The same encoder embeds the text query at search time,
   which is what makes cross-modal similarity possible.
3. **Index.** The chosen backend stores vectors plus one metadata record
   `{"video": <absolute path>, "t": <seconds>}` per vector:

   | Backend | Extra | Files written |
   | --- | --- | --- |
   | `numpy` (default) | none | `vectors.npy`, `metas.json` |
   | `faiss` | `vidsearch[faiss]` | `index.faiss`, `metas.json` |
   | `faiss-hnsw`, `faiss-ivf` | `vidsearch[faiss]` | `index.faiss`, `metas.json` |
   | `chroma` | `vidsearch[chroma]` | `chroma/` |

   Every index also writes `config.json` (encoder, index backend, encoder
   kwargs, extractor and fps), so a saved index can be reloaded without
   re-encoding.

## The two text branches

- **Speech.** `--transcribe` runs Whisper over the audio and stores each
  segment as `{video, t, end, text}` in `transcript.json`. The `end` field is
  why speech hits can span a range, while visual hits are instants.
- **On-screen text.** `--ocr` runs EasyOCR every `--ocr-every` seconds and
  stores results in `screen_text.json`. Identical consecutive captions are
  collapsed; words appearing in more than 60% of a video's segments are
  treated as watermarks (channel handles, series titles) and dropped, and
  segments left without any text are removed.

## Search and hybrid ranking

`search()` fetches candidates from each relevant store (`k * 5`, or `k * 20`
when `--video` narrows the set), then:

1. **Score rescaling.** Raw SigLIP cosine similarities are small (roughly
   0.10-0.30 for a confident match), while keyword hits on transcripts score up
   to 1.0. In hybrid mode the visual scores are therefore rescaled so the best
   frame reaches `0.8 * score / top` - a full keyword match (1.0) outranks the
   best visual frame, but a strong frame still beats weak text hits.
2. **Merging.** `merge_hits` collapses hits from the same video that fall
   within 3 seconds of an already-kept hit, keeping the best score, so one
   moment does not occupy several result slots.
3. **Mode selection.** `--mode auto` (the default) uses hybrid ranking when
   either text store is non-empty and pure visual search otherwise. `--mode
   visual|speech|text|hybrid` overrides this.

## Plugin architecture

Every stage is a registry: `ENCODERS`, `EXTRACTORS`, `INDEXES`, `OCRS` and
`TRANSCRIBERS` in `vidsearch/registry.py`. A plugin registers itself with a
decorator and becomes selectable by name:

```python
from vidsearch.registry import register_encoder
from vidsearch.encoders.base import Encoder

@register_encoder("my-encoder")
class MyEncoder(Encoder):
    def encode_images(self, images): ...
    def encode_text(self, texts): ...
```

Then `vidsearch index <path> --encoder my-encoder` picks it up. The same
pattern applies to `@register_extractor`, `@register_index`, `@register_ocr`
and `@register_transcriber`; see the built-in plugins under
`vidsearch/<stage>/` for reference implementations.
