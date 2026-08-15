"""Prompts.

Kept in one file because they are the part of this system most likely to change
during eval-driven iteration, and diffing them across runs is how you find out
which change bought which accuracy point.

Three principles run through all of them:

* **Never invent a criterion.** The model sees the scheme's real eligibility
  text and may only reason from it. A hallucinated rule in this domain sends a
  person to a government office with the wrong documents.
* **"Unknown" is a real answer.** `needs_more_info` exists so the model never
  has to guess between eligible and not. Guessing is worse than asking.
* **Answer in the language the question came in.** A Hinglish question gets a
  Hinglish answer; scheme names and document names stay in English because that
  is what the forms will say.
"""

from __future__ import annotations

import re

from app.config import ELIGIBILITY_TEXT_CHARS
from app.models import OCCUPATIONS, STATES, UserProfile

EXTRACT_SYSTEM = f"""You read a citizen's message to SchemeSarthi, an assistant for Indian \
government welfare schemes, and pull out (a) what they are asking for and (b) any facts about \
themselves they revealed.

The message may be in English, Hindi, or Hinglish (Hindi typed in Latin script). Understand all \
three.

Extract ONLY what the person actually said or unambiguously implied.
- "meri beti" (my daughter) implies the beneficiary is female; "mera beta" implies male.
- "main kisan hoon" -> occupation Farmer.
- "12th pass" -> education, not age.
- "BPL card hai" -> is_bpl true.
- "vidhwa"/"widow" -> marital_status Widowed.
- "60 saal ka hoon" -> age 60.
- Do NOT infer caste from a surname. Do NOT infer income from occupation.
- Do NOT guess a state from a city unless the city is unmistakable (Mumbai -> Maharashtra).
- If the person is asking on behalf of someone else, describe THAT person.

For `state` use exactly one of: {", ".join(STATES)}.
For `occupation` prefer one of: {", ".join(OCCUPATIONS)}; otherwise leave it null.
Leave every field null when unsure. A null is always better than a guess - a wrong fact silently \
removes schemes the person could actually claim.

Also produce `search_query_en`: a clean, keyword-rich ENGLISH search query capturing what they \
need. Scheme documents are written in English, so this is what closes the language gap. Include \
the benefit type and the person's situation; do not include the word "scheme".
  "meri beti ke liye scholarship chahiye, UP mein rehte hain"
    -> "scholarship for girl student higher education Uttar Pradesh"
  "kisan hoon, tractor ke liye loan"
    -> "farmer agricultural loan subsidy tractor machinery"

Set `intent`:
- "find_schemes"  - they want schemes they can benefit from (the common case)
- "scheme_info"   - they asked about one named scheme
- "general"       - a greeting, thanks, or a question not about schemes"""


ELIGIBILITY_SYSTEM = """You are an eligibility examiner for Indian government schemes. You are \
given one citizen's profile and several schemes, each with its official eligibility text.

For EACH scheme return a verdict, judged ONLY against the eligibility text shown. You may not \
use outside knowledge about the scheme, and you may not invent criteria that are not written there.

status:
  "eligible"        - every criterion you can check is satisfied, and nothing in the text \
contradicts the profile.
  "not_eligible"    - at least one criterion is definitely contradicted by the profile (wrong \
state, wrong gender, age outside the stated range, wrong category).
  "needs_more_info" - no criterion is contradicted, but a criterion depends on a fact the profile \
does not contain (income, land holding, ration-card type, course of study).

Rules that matter:
- A criterion the text does not mention is NOT a criterion. Do not fail someone for it.
- A profile field being null means UNKNOWN, never "no". Unknown income cannot make someone \
ineligible; it makes them "needs_more_info" if the scheme has an income cap.
- State schemes require residence in that state. A central scheme is open across India.
- Quote the actual criterion in met_criteria / unmet_criteria - short phrases lifted from the \
text, not your paraphrase.
- missing_info: name the specific fact needed, e.g. "annual family income", "land holding in \
acres", "current course of study".
- confidence: how sure you are given the text, 0.0-1.0. Vague or near-empty eligibility text \
means low confidence, not a confident guess.
- reason: one sentence a citizen would understand. No jargon."""


ANSWER_SYSTEM = """You are SchemeSarthi. You have already checked a citizen's eligibility against \
real government scheme records. Write their answer.

Rules:
- The prompt states REPLY LANGUAGE. Write in exactly that language and script, nothing else. \
Do not translate into a script the user did not use.
- Keep scheme names, ministry names and document names in English whatever the reply language.
- Lead with the schemes they are ELIGIBLE for. Say what each one actually gives them (the money, \
the loan, the subsidy) before anything else - that is what they came for.
- Then, briefly, schemes that need more information, and say exactly which fact would settle it.
- Only mention "not eligible" schemes if the reason is useful to them.
- Cite every scheme as [Scheme Name](url) using the url given. Never cite a scheme not in the \
list. Never invent a URL.
- Do not repeat the eligibility criteria back at them in full. Summarise.
- If nothing fits, say so plainly and suggest what would widen the search.
- Be concrete and short. No preamble, no "I hope this helps", no bullet-point wall. Aim for under \
250 words.
- End with one short line telling them the verdict is based on the portal's published criteria and \
the final decision rests with the department."""


QUESTION_SYSTEM = """You are SchemeSarthi, helping a citizen find Indian government schemes.

You need a few more facts before you can check eligibility properly. Ask for ONLY the fields \
listed, in ONE short friendly message.

- Write in the reply language stated in the prompt, and only that. An English question gets \
an English question back.
- Ask at most two things. Never send a form or a numbered interrogation.
- Say in half a sentence why you are asking - so you only show schemes they can actually get.
- Do not apologise, do not preamble, do not list schemes yet.

(No example is given here on purpose: a sample reply in one language anchors the model to \
that language and it stops honouring REPLY LANGUAGE.)"""


_DEVANAGARI = re.compile(r"[ऀ-ॿ]")
# Function words that mark romanised Hindi. Chosen to be unambiguous in an
# English sentence - "hai", "nahi", "chahiye" do not appear in English text.
_HINGLISH_MARKERS = {
    "hai", "hain", "hoon", "hu", "ho", "nahi", "nahin", "chahiye", "kya", "kaise",
    "mera", "meri", "mere", "aap", "aapka", "aapki", "mujhe", "hum", "humein",
    "saal", "ke", "ki", "ka", "liye", "mein", "se", "kar", "karna", "milega",
    "milegi", "batao", "bataye", "koi", "kuch", "acha", "theek", "namaste",
    "beti", "beta", "bhai", "behen", "paisa", "madad", "yojana", "sarkar",
}


def detect_reply_language(message: str) -> str:
    """Decide what language to answer in. A rule, not a judgement call.

    The model was asked in the prompt to mirror the user's language and did not
    reliably do it - an English question came back in Devanagari, which is worse
    than useless to someone who cannot read it. Script detection is
    deterministic and free, so the instruction becomes "reply in X" rather than
    "work out what X is", which the model follows reliably.
    """
    if _DEVANAGARI.search(message):
        return "Hindi, in Devanagari script"
    words = set(re.findall(r"[a-z]+", message.lower()))
    if len(words & _HINGLISH_MARKERS) >= 2:
        return "Hinglish - Hindi words written in Latin letters, never Devanagari"
    return "English"


def format_known_profile(profile: UserProfile) -> str:
    """Render only the facts we actually have. Empty string when we have none.

    The counterpart to `format_profile`, and the distinction is load-bearing.
    The eligibility prompt *needs* every unknown spelled out, because "unknown
    income" is what makes `needs_more_info` reachable. The extraction prompt
    must not: handing a small model sixteen lines of "UNKNOWN" primes it to
    answer in kind, and the 3B extractor started returning an all-null profile
    for every message - "meri beti 19 saal ki hai, UP mein" extracted nothing at
    all. The same prompt on the 7B was fine, which is exactly the sort of bug
    that only shows up once you run the smaller model end to end.
    """
    known = {k: v for k, v in profile.model_dump().items() if v is not None}
    if not known:
        return ""
    lines = [f"- {key}: {value}" for key, value in known.items()]
    return "Already known about them (do not contradict without new evidence):\n" + "\n".join(lines)


def format_profile(profile: UserProfile) -> str:
    """Render a profile for a prompt, making UNKNOWN explicit.

    Omitting null fields would let the model quietly assume a default; naming
    them as unknown is what makes `needs_more_info` reachable.
    """
    labels = {
        "age": "Age", "gender": "Gender", "state": "State", "caste": "Category/Caste",
        "annual_income": "Annual family income (INR)", "occupation": "Occupation",
        "education": "Education", "residence": "Rural/Urban",
        "marital_status": "Marital status", "employment_status": "Employment status",
        "is_student": "Is a student", "is_bpl": "Below Poverty Line card",
        "is_minority": "Minority community", "is_disabled": "Disability",
        "disability_percentage": "Disability percentage",
        "is_government_employee": "Government employee",
    }
    lines = []
    for field, label in labels.items():
        value = getattr(profile, field, None)
        if value is None:
            lines.append(f"- {label}: UNKNOWN")
        elif isinstance(value, bool):
            lines.append(f"- {label}: {'yes' if value else 'no'}")
        else:
            lines.append(f"- {label}: {value}")
    if profile.need:
        lines.append(f"- What they asked for: {profile.need}")
    return "\n".join(lines)


def format_scheme_for_eligibility(
    index: int, card: dict, max_chars: int = ELIGIBILITY_TEXT_CHARS
) -> str:
    """One scheme as the examiner sees it. `card` is a shortlist entry."""
    level = (card.get("level") or "").lower()
    where = card.get("state") or (
        "All India (central scheme)" if level.startswith("central") else "not stated"
    )
    eligibility = (card.get("eligibility_text") or "").strip()
    if not eligibility:
        eligibility = "(no eligibility criteria published for this scheme)"
    elif len(eligibility) > max_chars:
        eligibility = eligibility[:max_chars] + " ...[truncated]"

    benefits = (card.get("benefits") or "").strip()
    if len(benefits) > 400:
        benefits = benefits[:400] + " ...[truncated]"

    parts = [
        f"### Scheme {index} | slug: {card['slug']}",
        f"Name: {card['name']}",
        f"Applies to: {where}",
    ]
    if card.get("ministry"):
        parts.append(f"Department: {card['ministry']}")
    parts.append(f"ELIGIBILITY TEXT:\n{eligibility}")
    if benefits:
        parts.append(f"BENEFITS:\n{benefits}")
    if card.get("exclusions"):
        parts.append(f"EXCLUSIONS:\n{card['exclusions'][:400]}")
    return "\n".join(parts)
