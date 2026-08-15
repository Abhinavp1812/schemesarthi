"""Turn a scheme into retrievable chunks.

Schemes are not uniform blobs. A scheme has an identity (what it is, who runs
it), a gate (who may apply) and a payoff (what you get), and user questions land
squarely on one of those three. Chunking along that seam means "who is eligible
for a widow pension in Bihar" retrieves eligibility text rather than a
paragraph of ministry boilerplate that happens to share vocabulary.

Every chunk restates the scheme name. Chunks are retrieved out of context, and a
bare bullet list of criteria with no subject attached is nearly useless to the
model that has to reason over it.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field

from app.models import Scheme

# bge-small handles 512 tokens; ~1,600 characters keeps us inside that with room
# for the name header, without shredding eligibility lists into fragments.
MAX_CHARS = 1600
OVERLAP_CHARS = 200


@dataclass
class Chunk:
    id: str
    slug: str
    section: str
    text: str
    metadata: dict = field(default_factory=dict)


def _split(text: str, max_chars: int = MAX_CHARS, overlap: int = OVERLAP_CHARS) -> list[str]:
    """Split on paragraph boundaries, falling back to a hard cut only if needed."""
    text = text.strip()
    if len(text) <= max_chars:
        return [text] if text else []

    paragraphs = [p.strip() for p in text.split("\n") if p.strip()]
    parts: list[str] = []
    current = ""
    for para in paragraphs:
        if len(current) + len(para) + 1 <= max_chars:
            current = f"{current}\n{para}" if current else para
            continue
        if current:
            parts.append(current)
            # Carry a little context forward so a criterion split across the
            # boundary is still readable in the second chunk.
            current = (current[-overlap:] + "\n" + para) if overlap else para
        else:
            for i in range(0, len(para), max_chars):
                parts.append(para[i:i + max_chars])
            current = ""
    if current:
        parts.append(current)
    return [p for p in parts if p.strip()]


def _header(scheme: Scheme) -> str:
    bits = [scheme.name]
    if scheme.short_title and scheme.short_title.lower() != scheme.name.lower():
        bits.append(f"({scheme.short_title})")
    level = (scheme.level or "").lower()
    where = scheme.state or ("All India" if level.startswith("central") else None)
    if where:
        bits.append(f"- {where}")
    if scheme.ministry:
        bits.append(f"| {scheme.ministry}")
    return " ".join(bits)


def chunk_scheme(scheme: Scheme) -> list[Chunk]:
    header = _header(scheme)
    base_meta = {
        "slug": scheme.slug,
        "name": scheme.name,
        "level": scheme.level or "",
        "state": scheme.state or "",
        "ministry": scheme.ministry or "",
        "categories": ", ".join(scheme.categories),
    }
    chunks: list[Chunk] = []

    def add(section: str, body: str | None, extra: str = "") -> None:
        if not body:
            return
        for i, part in enumerate(_split(body)):
            text = f"{header}\n{extra}{section.upper()}: {part}" if extra or section else part
            chunks.append(
                Chunk(
                    id=f"{scheme.slug}::{section}::{i}",
                    slug=scheme.slug,
                    section=section,
                    text=text,
                    metadata={**base_meta, "section": section},
                )
            )

    overview_parts = [p for p in (scheme.brief_description, scheme.detailed_description) if p]
    if scheme.tags:
        overview_parts.append("Tags: " + ", ".join(scheme.tags))
    if scheme.categories:
        overview_parts.append("Categories: " + ", ".join(scheme.categories))
    add("overview", "\n".join(overview_parts))

    eligibility = scheme.eligibility_text or ""
    if scheme.exclusions:
        eligibility = f"{eligibility}\nExclusions: {scheme.exclusions}".strip()
    add("eligibility", eligibility)

    add("benefits", scheme.benefits)

    if not chunks:
        # A scheme with no detail text at all still needs to be findable by name.
        chunks.append(
            Chunk(
                id=f"{scheme.slug}::name::0",
                slug=scheme.slug,
                section="name",
                text=header,
                metadata={**base_meta, "section": "name"},
            )
        )
    return chunks


def chunk_all(schemes: Iterable[Scheme]) -> list[Chunk]:
    out: list[Chunk] = []
    for scheme in schemes:
        out.extend(chunk_scheme(scheme))
    return out
