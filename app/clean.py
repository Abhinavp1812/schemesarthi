"""Raw myScheme JSON -> clean Python dicts.

The API returns a CMS dump: HTML entities escaped twice (&amp;quot;), stray
<br> tags, {"label": .., "value": ..} pairs where a plain string would do.
This is the ONLY file allowed to know about that mess.
"""

import html
import re

_BR = re.compile(r"<\s*br\s*/?\s*>", re.IGNORECASE)
_TAGS = re.compile(r"<[^>]{1,80}>")
_BLANK_LINES = re.compile(r"\n{3,}")
_SPACES = re.compile(r"[ \t]{2,}")


def clean_text(value: str | None) -> str | None:
    if not value:
        return None
    text = html.unescape(html.unescape(value))   # twice: it was escaped twice
    text = _BR.sub("\n", text)
    text = _TAGS.sub("", text)
    text = text.replace("\xa0", " ")
    text = _SPACES.sub(" ", text)
    text = _BLANK_LINES.sub("\n\n", text)
    text = "\n".join(line.rstrip() for line in text.splitlines()).strip()
    return text or None


def label(value) -> str | None:
    """{"value": "state", "label": "State"} -> "State"."""
    if isinstance(value, dict):
        return value.get("label") or value.get("value")
    return str(value) if value is not None else None


def summary_from_hit(hit: dict) -> dict | None:
    """One search result -> the catalogue fields of a scheme."""
    f = hit.get("fields") or {}
    if not f.get("slug") or not f.get("schemeName"):
        return None
    states = [s for s in (f.get("beneficiaryState") or []) if s and s != "All"]
    return {
        "slug": f["slug"],
        "name": f["schemeName"].strip(),
        "short_title": f.get("schemeShortTitle"),
        "level": f.get("level"),
        "state": states[0] if states else None,   # "All" = nationwide, not a state
        "ministry": f.get("nodalMinistryName"),
        "categories": list(f.get("schemeCategory") or []),
        "tags": list(f.get("tags") or []),
        "brief_description": f.get("briefDescription"),
    }


def detail_fields(data: dict) -> dict:
    """The detail endpoint's `data` -> the long-text fields we store."""
    en = data.get("en") or {}
    content = en.get("schemeContent") or {}
    eligibility = en.get("eligibilityCriteria") or {}

    steps = []
    for block in en.get("applicationProcess") or []:
        if not isinstance(block, dict):
            continue
        head = f"{block.get('mode') or 'Application'} application"
        if block.get("url"):
            head += f" ({block['url']})"
        body = clean_text(block.get("process_md"))
        steps.append(head + ("\n" + body if body else ""))

    return {
        "detailed_description": clean_text(content.get("detailedDescription_md")),
        "benefits": clean_text(content.get("benefits_md")),
        "eligibility_text": clean_text(eligibility.get("eligibilityDescription_md")),
        "exclusions": clean_text(content.get("exclusions_md")),
        "application_process": "\n\n".join(steps) or None,
    }
