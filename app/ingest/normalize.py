"""Raw myScheme JSON -> validated `Scheme` objects.

The upstream payload is a CMS dump: rich-text trees alongside pre-rendered
markdown, HTML entities double-escaped, `<br>` tags sprinkled through prose, and
label/value pairs where a plain string would do. This module is the one place
that mess is allowed to exist; everything downstream sees clean text.
"""

from __future__ import annotations

import html
import re
from typing import Any

from app.models import Scheme, SchemeSummary

_BR = re.compile(r"<\s*br\s*/?\s*>", re.IGNORECASE)
_TAGS = re.compile(r"<[^>]{1,80}>")
_BLANKS = re.compile(r"\n{3,}")
_SPACES = re.compile(r"[ \t]{2,}")


def clean_markdown(value: str | None) -> str | None:
    """Un-escape and de-noise a `*_md` field without destroying its structure.

    Entities are unescaped twice because the CMS stores already-escaped HTML and
    the API escapes it again on the way out - `&amp;quot;` is common.
    """
    if not value:
        return None
    text = html.unescape(html.unescape(value))
    text = _BR.sub("\n", text)
    text = _TAGS.sub("", text)
    text = text.replace(" ", " ")
    text = _SPACES.sub(" ", text)
    text = _BLANKS.sub("\n\n", text)
    text = "\n".join(line.rstrip() for line in text.splitlines())
    text = text.strip()
    return text or None


def _label(value: Any) -> str | None:
    """`{"value": "state", "label": "State"}` -> `"State"`."""
    if value is None:
        return None
    if isinstance(value, dict):
        return value.get("label") or value.get("value")
    return str(value)


def _labels(values: Any) -> list[str]:
    if not values:
        return []
    if isinstance(values, dict):
        label = _label(values)
        return [label] if label else []
    out = []
    for v in values:
        label = _label(v)
        if label:
            out.append(str(label))
    return out


def summary_from_hit(hit: dict) -> SchemeSummary | None:
    """One row of `data.hits.items` from the search endpoint."""
    fields = hit.get("fields") or {}
    slug = fields.get("slug")
    name = fields.get("schemeName")
    if not slug or not name:
        return None

    states = fields.get("beneficiaryState") or []
    state = None
    if isinstance(states, list):
        # "All" here means nationwide, which is level information, not a state.
        real = [s for s in states if s and s != "All"]
        state = real[0] if real else None

    return SchemeSummary(
        slug=slug,
        name=name,
        short_title=fields.get("schemeShortTitle"),
        level=fields.get("level"),
        state=state,
        ministry=fields.get("nodalMinistryName"),
        categories=list(fields.get("schemeCategory") or []),
        tags=list(fields.get("tags") or []),
        brief_description=fields.get("briefDescription"),
        close_date=fields.get("schemeCloseDate"),
    )


def _application_process(blocks: Any) -> str | None:
    if not blocks:
        return None
    parts = []
    for block in blocks:
        if not isinstance(block, dict):
            continue
        mode = block.get("mode")
        url = block.get("url")
        body = clean_markdown(block.get("process_md"))
        header = f"**{mode} application**" if mode else "**Application**"
        if url:
            header += f" ({url})"
        parts.append(header + ("\n" + body if body else ""))
    return "\n\n".join(parts) or None


def scheme_from_detail(
    data: dict | None, summary: SchemeSummary | None = None
) -> Scheme | None:
    """`data` is the `data` object of the detail endpoint response.

    Returns None when the portal lists a scheme in search but serves no detail
    document for it (it answers 200 with `data: null`). That is an upstream gap,
    not an error - the caller records it and moves on.
    """
    if not data:
        return None
    slug = data.get("slug")
    en = data.get("en") or {}
    basic = en.get("basicDetails") or {}
    content = en.get("schemeContent") or {}
    eligibility = en.get("eligibilityCriteria") or {}

    name = basic.get("schemeName") or (summary.name if summary else None)
    if not slug or not name:
        return None

    level = _label(basic.get("level"))
    state = _label(basic.get("state"))
    ministry = _label(basic.get("nodalMinistryName")) or _label(basic.get("nodalDepartmentName"))

    categories = _labels(basic.get("schemeCategory"))
    if summary and not categories:
        categories = summary.categories
    tags = list(basic.get("tags") or (summary.tags if summary else []))

    dbt = basic.get("dbtScheme")
    if isinstance(dbt, str):
        dbt = dbt.strip().lower() in {"yes", "true", "1"}

    return Scheme(
        slug=slug,
        name=name,
        short_title=basic.get("schemeShortTitle") or (summary.short_title if summary else None),
        level=level or (summary.level if summary else None),
        state=state or (summary.state if summary else None),
        ministry=ministry or (summary.ministry if summary else None),
        categories=categories,
        tags=[str(t) for t in tags],
        brief_description=clean_markdown(content.get("briefDescription"))
        or (summary.brief_description if summary else None),
        close_date=basic.get("schemeCloseDate") or (summary.close_date if summary else None),
        detailed_description=clean_markdown(content.get("detailedDescription_md")),
        benefits=clean_markdown(content.get("benefits_md")),
        eligibility_text=clean_markdown(eligibility.get("eligibilityDescription_md")),
        exclusions=clean_markdown(content.get("exclusions_md")),
        application_process=_application_process(en.get("applicationProcess")),
        # The public API exposes no documents-required field; the portal renders
        # that tab from a separate authenticated service. Left null on purpose
        # rather than inferred, so nothing downstream cites a document list we
        # never actually saw.
        documents_required=None,
        references=[r for r in (content.get("references") or []) if isinstance(r, dict)],
        benefit_type=_label(content.get("benefitTypes")),
        dbt_scheme=dbt if isinstance(dbt, bool) else None,
        target_beneficiaries=_labels(basic.get("targetBeneficiaries")),
    )
