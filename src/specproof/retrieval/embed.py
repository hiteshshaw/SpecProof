"""Local dense embedding retriever with offline TF-IDF fallback."""

from __future__ import annotations

import threading
from typing import Optional

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from specproof.schemas import Chunk

_MODEL_CACHE: dict[str, object] = {}
_MODEL_LOCK = threading.Lock()


def _get_sentence_transformer(model_name: str) -> tuple[Optional[object], Optional[str]]:
    with _MODEL_LOCK:
        if model_name in _MODEL_CACHE:
            return _MODEL_CACHE[model_name], None
        try:
            from sentence_transformers import SentenceTransformer

            try:
                model = SentenceTransformer(model_name, device="cpu", local_files_only=True)
            except Exception:
                model = SentenceTransformer(model_name, device="cpu")
            _MODEL_CACHE[model_name] = model
            return model, None
        except Exception as exc:
            return None, f"{type(exc).__name__}: {exc}"


class DenseIndex:
    """Dense vector similarity index over chunks (SentenceTransformer or TF-IDF fallback)."""

    def __init__(
        self,
        chunks: list[Chunk],
        model_name: str = "BAAI/bge-small-en-v1.5",
        allow_transformer: bool = True,
    ) -> None:
        self.chunks = chunks
        self.model_name = model_name
        self.backend = "none"
        self.warning: Optional[str] = None
        if allow_transformer and chunks:
            self._model, err = _get_sentence_transformer(model_name)
            if err:
                self.warning = (
                    f"Dense transformer '{model_name}' failed to load ({err}); "
                    "falling back to lightweight retrieval."
                )
        else:
            self._model = None
        self._embeddings: Optional[np.ndarray] = None
        self._tfidf: Optional[TfidfVectorizer] = None
        self._tfidf_matrix = None

        if not chunks:
            return

        texts = [c.text or " " for c in chunks]
        if self._model is not None:
            try:
                emb = self._model.encode(texts, normalize_embeddings=True, show_progress_bar=False)  # type: ignore[attr-defined]
                self._embeddings = np.asarray(emb, dtype=np.float32)
                self.backend = f"sentence-transformers:{model_name}"
                return
            except Exception as exc:
                self._model = None
                self.warning = f"Dense encode failed ({type(exc).__name__}: {exc}); falling back."

        # Graceful offline fallback (Decision D-004)
        self._tfidf = TfidfVectorizer(ngram_range=(1, 2), lowercase=True)
        self._tfidf_matrix = self._tfidf.fit_transform(texts)
        self.backend = "tfidf-fallback"

    def search(self, query: str, top_k: int = 10) -> list[tuple[int, float]]:
        """Return list of (chunk_index, cosine_similarity_0_1) sorted descending."""
        if not self.chunks or not query.strip():
            return []

        if self._model is not None and self._embeddings is not None:
            q_emb = np.asarray(
                self._model.encode([query], normalize_embeddings=True, show_progress_bar=False),  # type: ignore[attr-defined]
                dtype=np.float32,
            )
            sims = (self._embeddings @ q_emb[0]).tolist()
        elif self._tfidf is not None and self._tfidf_matrix is not None:
            q_vec = self._tfidf.transform([query])
            sims = cosine_similarity(self._tfidf_matrix, q_vec).ravel().tolist()
        else:
            return []

        ranked = sorted(enumerate(sims), key=lambda x: float(x[1]), reverse=True)[:top_k]
        return [(idx, max(0.0, min(1.0, float(s)))) for idx, s in ranked]

