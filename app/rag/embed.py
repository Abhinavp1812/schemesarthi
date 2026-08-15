"""Local embeddings. No API, no key, no per-call cost.

bge-small-en-v1.5 is 384-dimensional and runs on CPU fast enough to index the
whole catalogue in a couple of minutes. It is an asymmetric model: passages are
embedded bare, but queries must carry an instruction prefix. Skipping that
prefix costs real retrieval quality, so the distinction is enforced here rather
than left to callers to remember.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Sequence

from app.config import EMBED_BATCH, EMBED_MODEL

log = logging.getLogger(__name__)

QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

_model = None
_lock = threading.Lock()


def get_model():
    """Load once, lazily. Import is deferred so importing the API does not pull
    torch into memory until something actually needs to embed."""
    global _model
    if _model is None:
        with _lock:
            if _model is None:
                from sentence_transformers import SentenceTransformer

                log.info("loading embedding model %s", EMBED_MODEL)
                _model = SentenceTransformer(EMBED_MODEL, device="cpu")
    return _model


def embed_documents(texts: Sequence[str], batch_size: int = EMBED_BATCH,
                    show_progress: bool = False) -> list[list[float]]:
    if not texts:
        return []
    vectors = get_model().encode(
        list(texts),
        batch_size=batch_size,
        normalize_embeddings=True,  # cosine similarity becomes a dot product
        show_progress_bar=show_progress,
        convert_to_numpy=True,
    )
    return vectors.tolist()


def embed_query(text: str) -> list[float]:
    vector = get_model().encode(
        QUERY_PREFIX + text,
        normalize_embeddings=True,
        convert_to_numpy=True,
    )
    return vector.tolist()


def dimension() -> int | None:
    return get_model().get_sentence_embedding_dimension()
