"""Optional sentence embeddings for semantic speech matching (issue #51).

CLIP-family text towers cannot do this job: their text embeddings live in a
narrow cone, so unrelated sentences score about as high as related ones
(measured: "money" vs "the weather is nice today" scores 0.89, "money" vs
"nine billion dollars" 0.91, on ViT-B-32; same overlap on SigLIP). Sentence
embedding models separate them cleanly, and also cover Bangla speech.

Of the multilingual models measured (MiniLM-L12, mpnet-base, e5-small),
paraphrase-multilingual-mpnet-base-v2 was the only one whose top hit stayed
correct for every realistic English and Bangla query, so it is the default.
"""
import numpy as np

SEMANTIC_MODEL = "sentence-transformers/paraphrase-multilingual-mpnet-base-v2"


class SentenceEmbedder:
    """Wraps a sentence-transformers model behind the one method the pipeline needs.

    The heavy import stays inside __init__ so the core stays importable without
    sentence-transformers (it is an optional extra, vidsearch[semantic]).
    """

    def __init__(self, model: str = SEMANTIC_MODEL):
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError:
            raise SystemExit(
                "Semantic speech search needs sentence-transformers: pip install vidsearch[semantic]"
            ) from None
        self.model = SentenceTransformer(model)
        self.dim = self.model.get_sentence_embedding_dimension()

    def encode(self, texts) -> np.ndarray:
        """Return float32 array of shape (N, dim), L2-normalized."""
        vecs = self.model.encode(list(texts), normalize_embeddings=True, convert_to_numpy=True)
        return np.asarray(vecs, dtype="float32")
