"""The vector store: exact search over a numpy matrix, persisted in SQLite.

This started on Chroma. At this corpus size that turned out to be the wrong
trade, for two reasons.

**It was not reliable.** Chroma's persisted HNSW segment failed to load in a
second process after a clean write (`Error loading hnsw index`), and after
rebuilding the segment, queries failed again with `Internal error: Error finding
id`. Two distinct corruptions of the same index, on data that was itself intact.

**It was not buying anything.** 13,673 chunks x 384 dimensions is a 21 MB
float32 matrix. Because the vectors are L2-normalised, cosine similarity is one
matrix-vector product - about 5 ms, exhaustively, over the entire catalogue. An
approximate nearest-neighbour index exists to avoid an O(n) scan; at n = 13,673
that scan is already faster than the network hop it would save. ANN was adding a
binary persistence format, a background compactor and a dependency, in exchange
for approximate answers to a problem that has an exact one.

So the vectors live in the same SQLite file as everything else, which keeps the
project's rule intact - one source of truth, index rebuildable at any time - and
search is exact, deterministic and reproducible. That last property matters more
than it sounds: an ANN index makes eval numbers depend on graph-construction
order, so a re-run can move a score without anything having changed.

If the catalogue ever reached the low millions, this decision flips and an ANN
index earns its place. It is 4,800 schemes.
"""

from __future__ import annotations

import logging
import sqlite3
import threading
from dataclasses import dataclass

import numpy as np

from app import db

log = logging.getLogger(__name__)

DTYPE = np.float32


@dataclass
class Hit:
    chunk_id: str
    slug: str
    section: str
    text: str
    score: float


class VectorStore:
    """In-memory matrix, loaded lazily from SQLite and cached per process."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._ids: list[str] = []
        self._slugs: np.ndarray = np.empty(0, dtype=object)
        self._sections: list[str] = []
        self._matrix: np.ndarray | None = None
        self._rows_by_slug: dict[str, list[int]] = {}
        self._loaded = False

    # -- lifecycle ---------------------------------------------------------

    def invalidate(self) -> None:
        with self._lock:
            self._loaded = False
            self._matrix = None
            self._rows_by_slug = {}

    def load(self, conn: sqlite3.Connection | None = None) -> None:
        with self._lock:
            if self._loaded:
                return
            owns = conn is None
            conn = conn or db.connect()
            try:
                rows = conn.execute(
                    "SELECT id, slug, section, vector FROM chunks ORDER BY rowid"
                ).fetchall()
            except sqlite3.OperationalError:
                rows = []  # table not created yet
            finally:
                if owns:
                    conn.close()

            if not rows:
                self._ids, self._sections = [], []
                self._slugs = np.empty(0, dtype=object)
                self._matrix = np.zeros((0, 0), dtype=DTYPE)
                self._rows_by_slug = {}
                self._loaded = True
                return

            self._ids = [r["id"] for r in rows]
            self._sections = [r["section"] or "" for r in rows]
            slugs = [r["slug"] for r in rows]
            self._slugs = np.array(slugs, dtype=object)
            self._matrix = np.vstack(
                [np.frombuffer(r["vector"], dtype=DTYPE) for r in rows]
            )

            # slug -> row indices, so a candidate set from the structured
            # pre-filter becomes a cheap row selection instead of a scan.
            self._rows_by_slug = {}
            for i, slug in enumerate(slugs):
                self._rows_by_slug.setdefault(slug, []).append(i)

            self._loaded = True
            log.info("vector store loaded: %s chunks, %s dims",
                     self._matrix.shape[0], self._matrix.shape[1])

    def count(self) -> int:
        self.load()
        return 0 if self._matrix is None else int(self._matrix.shape[0])

    # -- search ------------------------------------------------------------

    def query(
        self,
        vector: list[float] | np.ndarray,
        n: int,
        candidates: set[str] | None = None,
        conn: sqlite3.Connection | None = None,
    ) -> list[Hit]:
        self.load(conn)
        if self._matrix is None or self._matrix.shape[0] == 0:
            return []

        query_vector = np.asarray(vector, dtype=DTYPE)
        norm = float(np.linalg.norm(query_vector))
        if norm > 0:
            query_vector = query_vector / norm

        if candidates is None:
            rows = None
            scores = self._matrix @ query_vector
        else:
            selected: list[int] = []
            for slug in candidates:
                selected.extend(self._rows_by_slug.get(slug, ()))
            if not selected:
                return []
            rows = np.fromiter(selected, dtype=np.int64, count=len(selected))
            scores = self._matrix[rows] @ query_vector

        n = min(n, scores.shape[0])
        if n <= 0:
            return []
        # argpartition finds the top n without sorting the other ~13k.
        top = np.argpartition(-scores, n - 1)[:n]
        top = top[np.argsort(-scores[top])]

        absolute = top if rows is None else rows[top]
        chunk_ids = [self._ids[i] for i in absolute]
        texts = self._texts_for(chunk_ids, conn)

        return [
            Hit(
                chunk_id=self._ids[i],
                slug=str(self._slugs[i]),
                section=self._sections[i],
                text=texts.get(self._ids[i], ""),
                score=float(scores[t]),
            )
            for t, i in zip(top, absolute, strict=True)
        ]

    def _texts_for(
        self, chunk_ids: list[str], conn: sqlite3.Connection | None = None
    ) -> dict[str, str]:
        """Chunk text is fetched for the winners only.

        Holding all 13,673 chunk bodies in memory alongside the matrix would
        cost far more than the vectors themselves, for text that is needed a
        handful of rows at a time.
        """
        if not chunk_ids:
            return {}
        owns = conn is None
        conn = conn or db.connect()
        try:
            placeholders = ",".join("?" for _ in chunk_ids)
            rows = conn.execute(
                f"SELECT id, text FROM chunks WHERE id IN ({placeholders})", chunk_ids
            ).fetchall()
            return {r["id"]: r["text"] for r in rows}
        finally:
            if owns:
                conn.close()


_store = VectorStore()


def get_store() -> VectorStore:
    return _store


def count() -> int:
    try:
        return _store.count()
    except Exception:  # noqa: BLE001 - /health must not crash on a missing index
        return 0
