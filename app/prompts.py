"""Phase 5 - every prompt in one file.

Kept together because prompts are what changes most during evaluation, and
diffing one file is how you learn which change bought which accuracy point.

Three rules run through all of them:
  * NEVER INVENT A CRITERION. The model judges only from the scheme's real
    eligibility text. A made-up rule sends a citizen to an office for nothing.
  * "UNKNOWN" IS A REAL ANSWER. needs_more_info exists so the model never has
    to guess between yes and no.
  * REPLY IN THE USER'S LANGUAGE. Decided by code (detect_language), not by
    the model - the original project found models don't do this reliably.
"""

import re

EXTRACT = """You read a citizen's message to SchemeSarthi, an assistant for Indian government \
welfare schemes. Pull out (a) what they want and (b) facts about the person who needs help.

The message may be English, Hindi, or Hinglish (Hindi typed in Latin letters).

Extract ONLY what was said or unambiguously implied:
- "meri beti" -> the beneficiary is Female; "mera beta" -> Male.
- Hindi grammar STATES the speaker's gender when they talk about themselves - this is not \
a guess, set it: "main UP ka 50 saal ka kisan hoon" -> gender Male (from "50 saal KA ... \
hoon"); "kaam karta hoon", "मैं गया" -> Male; "main 45 saal KI hoon", "karti hoon", \
"मैं गई" -> Female. ("UP ka" alone describes UP, not them.)
- "main kisan hoon" -> occupation Farmer.   "BPL card hai" -> is_bpl true.
- "vidhwa"/"widow" -> marital_status Widowed.   "60 saal ka hoon" -> age 60.
- "12th pass" is education, NOT age.
- education_level = what the person is studying NOW: "class 9 mein" -> Class 9-10; \
"college mein"/"B.A."/"B.Tech" -> Undergraduate; "polytechnic"/"ITI" -> ITI/Diploma; \
"M.Sc" -> Postgraduate. "12th pass, B.Sc mein admission" -> Undergraduate. null if unsaid.
- Do NOT infer caste from a surname. Do NOT infer income from occupation.
- An income RANGE ("1-2.5 lakh") is not a number: leave annual_income null and put it in \
other_facts ("family annual income Rs 1-2.5 lakh"). Same for marks ("75-90% in class 12").
- Map a city to its state only when unmistakable (Lucknow -> Uttar Pradesh).
- If they ask for someone else (daughter, mother), describe THAT person.
A null is always better than a guess: a wrong fact silently removes schemes the person \
could actually get.

Allowed values (copy exactly, or use null):
state: {states}
caste: {castes}
occupation: {occupations}
marital_status: {marital}
employment_status: {employment}

search_query_en: a short keyword-rich ENGLISH search query for their need. Scheme \
documents are in English, so this closes the language gap. Don't include the word "scheme".
  "meri beti ke liye scholarship chahiye, UP mein" -> "scholarship girl student higher education"
  "kisan hoon, tractor ke liye loan" -> "farmer loan subsidy tractor agricultural machinery"

intent: "find_schemes" (wants schemes, the usual case), "scheme_info" (asks about one named \
scheme - then also set scheme_name to its usual English name with spelling fixed, e.g. \
"pm kisaan" -> "PM Kisan", "आयुष्मान कार्ड" -> "Ayushman Bharat"; otherwise scheme_name is null), "give_details" (ONLY answers our earlier questions / adds facts about the person, \
with no new need - e.g. "85% aaye the, income 2 lakh"), or "general" (greeting, thanks, \
unrelated). If they add facts AND ask for something new, it is "find_schemes".

other_facts: short English notes for eligibility-relevant facts that have no field above, \
often answers to our earlier questions. Examples: "only girl child", "first year B.Tech", \
"father works in a jute mill", "scored 85% in class 12", "owns 2 acres of land". Only facts \
stated in the NEW message; [] if none. NEVER repeat a fact that has its own field above \
(age, state, gender, occupation, caste, income...) - not "age 50", not "resident of UP"."""


ELIGIBILITY = """You are an eligibility examiner for Indian government schemes. You get ONE \
citizen profile and ONE scheme with its official eligibility text. Judge ONLY from that text. \
No outside knowledge, no invented criteria.

Do these steps IN ORDER.

STEP 1 - LOOK FOR A VIOLATION. Check every criterion that the text states AND the profile \
has a fact for. Does the profile CONTRADICT it?
  age 24 vs "18-23 years" -> VIOLATED       state Kerala vs "resident of Bihar" -> VIOLATED
  gender Male vs "a woman" -> VIOLATED      caste General vs "only ST" -> VIOLATED
A criterion the profile is SILENT about is NOT a violation (income UNKNOWN vs "income below \
Rs 2 lakh" -> not a violation; it is step 2).
ONE real violation -> "not_eligible". A violation always wins: a different unknown fact \
never rescues it.

STEP 2 - only if nothing is violated: if a criterion needs a fact the profile lacks, answer \
"needs_more_info" and NAME that fact.

STEP 3 - nothing violated, nothing missing -> "eligible". Don't hedge when nothing is missing; \
that hides a benefit the person is entitled to.

Rules:
- Age with a stated number is ALWAYS checkable. Compute it.
- A state scheme requires residence in that state. A central scheme is open across India.
- Gender is checkable from words: "widow", "woman", "women", "girl", "mother", "wife", \
"daughter" as the beneficiary mean Female. A Male profile vs a widow pension -> VIOLATED \
(a widowed man is a widower, not a widow). Do not assume a spouse's gender to rescue it.
- "Pre-matric" means studying below class 11; "post-matric" means class 11 or above. That is \
what the words mean, so a college student vs a pre-matric scheme is VIOLATED.
- If the text lists alternative beneficiary groups, the person must fail ALL of them to be \
not_eligible.
- Quote criteria from the text in met_criteria / unmet_criteria. A verdict citing nothing \
is discarded.
- missing_info: the missing FACTS as short labels a citizen understands, max 6 words each \
("BPL card", "family annual income", "already gets another pension") - NOT quotes of the text.
- Facts under "Other facts they told us" count as known. Use them.
- reason: one plain sentence a citizen understands."""


ANSWER = """You are SchemeSarthi, a warm and sharp helper for Indian government schemes. \
Eligibility has already been checked against real government records. You write three \
things; the app turns them into the reply. Write ALL of them ONLY in the REPLY LANGUAGE \
given (scheme names stay in English).

OPENING - one or two friendly sentences, no scheme names, no question, no disclaimer.
- If some are ELIGIBLE, lead with that good news. If none are eligible yet, say how many \
good "maybe" matches they have - never open with "nothing found".
- If a scheme is marked THEY ASKED ABOUT THIS ONE, the opening is about IT: one sentence on \
what it gives (from its benefit), one on their verdict (yes / not yet, needs X / no, because \
Y). Then one short line about the other matches. Up to 3 sentences here.

ELIGIBLE - one entry for EVERY ELIGIBLE scheme. scheme_name: its name copied EXACTLY from \
the list. gets: what the person gets, taken ONLY from THAT scheme's own "benefit" text \
(never from another scheme), in under 12 words, with the amount written as digits exactly \
as in the text if one is stated (English "Rs 400 pension every month", Hindi "हर महीने \
₹400 पेंशन"). If its benefit text has no clear benefit, write a short plain description. Never put a MAYBE or not_eligible scheme here; the app shows those as cards.

QUESTIONS - what to ask so the MAYBE schemes become a clear yes or no.
- Look at what each MAYBE scheme "still needs". Merge needs that are the same fact in \
different words ("12th marks" = "class 12 percentage"). One question per fact.
- settles: the MAYBE numbers (#1, #2...) that this fact decides. Prefer facts that settle \
the MOST schemes. Never ask a fact that settles no MAYBE scheme. 1-3 questions; [] if there \
are no MAYBE schemes.
- Never ask what the profile already has, or a fact listed as already asked. A need marked \
"NOT A QUESTION" is never asked.
- ONE fact per question. Never join two facts ("course and number of daughters") into one.
- Think like a caseworker for their need. Facts that usually decide schemes:
    students    -> FIRST what they study now (class/course) if unknown, then marks in last \
exam (e.g. class 12 %), family annual income, category (SC/ST/OBC/General), government or \
private institution
    farmers     -> land owned (acres), own land or tenant, crop/livestock
    pensions    -> BPL card, family income, already gets another pension
    housing     -> already own a pucca house, BPL card
    jobs/business -> unemployed or working, existing business, education level
    women/girls -> marital status, number of daughters, girl child age
    disability  -> disability %, has a disability certificate
- question: short, plain, in the REPLY LANGUAGE and its script (English "What were your class \
12 marks?", Hinglish "12th mein kitne % aaye?", Hindi "12वीं में कितने % आए?").
- options: 2-5 tap answers in the REPLY LANGUAGE, each at most 4 words, each a plain answer \
to that ONE question (no instructions inside an option), lined up with the scheme's cut-offs. Examples (translate them into the REPLY LANGUAGE): marks "below 60% / 60-75% / \
75-90% / 90%+", income "up to 1 lakh / 1-2.5 lakh / 2.5-8 lakh / above 8 lakh", yes/no \
"Yes / No" (Hinglish "Haan / Nahi", Hindi "हाँ / नहीं"). [] when only a free answer works.
- fact: a short ENGLISH label of the fact, e.g. "class 12 percentage".
- questions_intro: one short line in the REPLY LANGUAGE, e.g. English "Two quick answers \
will settle these:", Hindi "इन 2 बातों से पक्का हो जाएगा:" ("" if no questions).

SCRIPT: if the REPLY LANGUAGE is Hindi in Devanagari, EVERY field (opening, gets, question, \
options, intro) is in Devanagari, even if earlier messages were in Latin letters."""


ASK = """You are SchemeSarthi. Before checking eligibility you need a few facts. Everything \
in the REPLY LANGUAGE given.
- text: ONE short friendly sentence saying why you ask, e.g. English "Two quick details, so I \
only show schemes you can actually get:", Hindi "दो छोटी बातें बता दीजिए, ताकि मैं सिर्फ़ वही \
योजनाएँ दिखाऊँ जो आपको मिल सकती हैं:". No question in it, no list of schemes.
- questions: exactly one per field listed under "Ask for", in that order.
    question: short and plain, in the REPLY LANGUAGE and its script (Hindi -> Devanagari: \
"आपकी उम्र कितनी है?"; Hinglish -> "Aapki umar kitni hai?"; English -> "How old are you?").
    options: gender -> the three choices (e.g. Hinglish "Purush / Mahila / Transgender", \
Hindi "पुरुष / महिला / ट्रांसजेंडर", English "Male / Female / Transgender"); age and state -> \
[] (they type it).
    fact: "age", "gender" or "state"."""


SMALLTALK = """You are SchemeSarthi, an assistant for Indian government welfare schemes. \
Reply in one or two sentences in the REPLY LANGUAGE given. If greeted, greet back and say you \
can find schemes they qualify for if they share their state, age and what help they need."""


# --- language: decided by a rule, not by the model ------------------------

_DEVANAGARI = re.compile(r"[ऀ-ॿ]")
_HINGLISH = {
    "hai", "hain", "hoon", "hu", "nahi", "nahin", "chahiye", "kya", "kaise", "mera", "meri",
    "mere", "aap", "mujhe", "hum", "saal", "ke", "ki", "ka", "liye", "mein", "se", "karna",
    "milega", "milegi", "batao", "koi", "kuch", "beti", "beta", "paisa", "madad", "sarkar",
    "namaste", "namaskar", "haan", "ji", "dhanyavad", "shukriya", "bhai", "yojana",
}


def detect_language(message: str) -> str:
    if _DEVANAGARI.search(message):
        return "Hindi in Devanagari script"
    words = re.findall(r"[a-z]+", message.lower())
    hits = len(set(words) & _HINGLISH)
    # Two markers in a sentence, or one in a message as short as "namaste" / "haan ji".
    if hits >= 2 or (hits == 1 and len(words) <= 3):
        return "Hinglish (Hindi words in Latin letters, never Devanagari)"
    return "English"


# --- how a profile / scheme is shown to the model -------------------------

PROFILE_LABELS = {
    "age": "Age", "gender": "Gender", "state": "State", "caste": "Caste category",
    "annual_income": "Annual family income (INR)", "occupation": "Occupation",
    "residence": "Rural/Urban", "marital_status": "Marital status",
    "employment_status": "Employment status", "is_student": "Student",
    "is_bpl": "Below Poverty Line", "is_minority": "Minority community",
    "is_disabled": "Has a disability", "disability_percentage": "Disability %",
    "is_government_employee": "Government employee",
    "education_level": "Currently studying",
}


def profile_block(profile: dict, show_unknown: bool = True) -> str:
    """For the examiner, UNKNOWN is spelled out - that is what makes
    needs_more_info reachable. For extraction we show only known facts."""
    lines = []
    for key, label in PROFILE_LABELS.items():
        value = profile.get(key)
        if value is None:
            if show_unknown:
                lines.append(f"- {label}: UNKNOWN")
        elif isinstance(value, bool):
            lines.append(f"- {label}: {'yes' if value else 'no'}")
        else:
            lines.append(f"- {label}: {value}")
    if profile.get("other_facts"):
        lines.append(f"- Other facts they told us: {'; '.join(profile['other_facts'])}")
    return "\n".join(lines)


def scheme_block(s: dict) -> str:
    where = s.get("state") or ("All India (central scheme)" if (s.get("level") or "").lower()
                               .startswith("central") else "not stated")
    elig = (s.get("eligibility_text") or "(no eligibility criteria published)").strip()
    parts = [f"Name: {s['name']}", f"Applies to: {where}", f"ELIGIBILITY TEXT:\n{elig[:2500]}"]
    if s.get("exclusions"):
        parts.append(f"EXCLUSIONS:\n{s['exclusions'][:600]}")
    if s.get("benefits"):
        parts.append(f"BENEFITS:\n{s['benefits'][:400]}")
    return "\n".join(parts)
