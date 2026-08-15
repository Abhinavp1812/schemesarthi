"""Pydantic contracts shared by ingest, retrieval, the agent and the API.

These models are the project's type backbone: the crawler writes `Scheme`, the
agent reads `UserProfile`, and the API speaks `AskRequest`/`ChatResponse`.
"""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field, field_validator

# --------------------------------------------------------------------------
# Controlled vocabularies. These strings are not invented: they are the exact
# facet values the myScheme search API itself uses, so a profile expressed in
# them can be matched against scheme metadata with no fuzzy string work.
# --------------------------------------------------------------------------

Gender = Literal["Male", "Female", "Transgender"]

Caste = Literal[
    "General",
    "Scheduled Caste (SC)",
    "Scheduled Tribe (ST)",
    "Other Backward Class (OBC)",
    "Particularly Vulnerable Tribal Group (PVTG)",
    "De-Notified, Nomadic, and Semi-Nomadic (DNT) communities",
]

Residence = Literal["Rural", "Urban"]

MaritalStatus = Literal["Never Married", "Married", "Widowed", "Divorced", "Separated"]

EmploymentStatus = Literal["Employed", "Unemployed", "Self-Employed/ Entrepreneur"]

STATES = [
    "Andaman and Nicobar Islands", "Andhra Pradesh", "Arunachal Pradesh", "Assam",
    "Bihar", "Chandigarh", "Chhattisgarh", "Dadra & Nagar Haveli and Daman & Diu",
    "Delhi", "Goa", "Gujarat", "Haryana", "Himachal Pradesh", "Jammu and Kashmir",
    "Jharkhand", "Karnataka", "Kerala", "Ladakh", "Lakshadweep", "Madhya Pradesh",
    "Maharashtra", "Manipur", "Meghalaya", "Mizoram", "Nagaland", "Odisha",
    "Puducherry", "Punjab", "Rajasthan", "Sikkim", "Tamil Nadu", "Telangana",
    "Tripura", "Uttar Pradesh", "Uttarakhand", "West Bengal",
]

# Closed enums over the same vocabularies. Used by the extraction schema rather
# than a free `str`, because the local runtime constrains generation to the JSON
# schema - so an enum makes an invalid state *unrepresentable* instead of merely
# discouraged by a prompt. That matters: the 3B extractor kept dropping `state`
# entirely when it was a free string with the valid values listed in prose, and
# state is the field that gates 4,000 of 4,200 schemes.
StateName = Literal[tuple(STATES)]  # type: ignore[valid-type]

OCCUPATIONS = [
    "Farmer", "Construction Worker", "Unorganized Worker", "Fishermen", "Artists",
    "Artisans, Spinners & Weavers", "Student", "Organized Worker", "Sportsperson",
    "Ex Servicemen", "Journalist", "Dairy Farmer", "Safai Karamchari",
    "Teacher / Faculty", "Coir Worker", "Street Vendor", "Health Worker",
    "Khadi Artisan", "Lawyer / Law Graduate / Advocate",
]

OccupationName = Literal[tuple(OCCUPATIONS)]  # type: ignore[valid-type]


# --------------------------------------------------------------------------
# Scheme records
# --------------------------------------------------------------------------

class SchemeSummary(BaseModel):
    """The shape returned by the search endpoint - cheap, one row per scheme."""

    slug: str
    name: str
    short_title: str | None = None
    level: str | None = None  # "Central" | "State"
    state: str | None = None
    ministry: str | None = None
    categories: list[str] = Field(default_factory=list)
    tags: list[str] = Field(default_factory=list)
    brief_description: str | None = None
    close_date: str | None = None


class Scheme(SchemeSummary):
    """A fully hydrated scheme: summary + the detail endpoint's long-form text."""

    detailed_description: str | None = None
    benefits: str | None = None
    eligibility_text: str | None = None
    exclusions: str | None = None
    application_process: str | None = None
    documents_required: str | None = None
    references: list[dict] = Field(default_factory=list)
    benefit_type: str | None = None
    dbt_scheme: bool | None = None
    target_beneficiaries: list[str] = Field(default_factory=list)
    content_hash: str | None = None
    fetched_at: datetime | None = None

    @property
    def source_url(self) -> str:
        return f"https://www.myscheme.gov.in/schemes/{self.slug}"


# --------------------------------------------------------------------------
# The user side
# --------------------------------------------------------------------------

class UserProfile(BaseModel):
    """What we know about the person asking. Every field is optional - the agent
    is expected to work with partial information and ask for the rest."""

    age: int | None = Field(default=None, ge=0, le=120)
    gender: Gender | None = None
    state: str | None = None
    caste: Caste | None = None
    annual_income: int | None = Field(
        default=None, ge=0, description="Household annual income in INR"
    )
    occupation: str | None = None
    education: str | None = None
    residence: Residence | None = None
    marital_status: MaritalStatus | None = None
    employment_status: EmploymentStatus | None = None
    is_student: bool | None = None
    is_bpl: bool | None = Field(default=None, description="Below Poverty Line card holder")
    is_minority: bool | None = None
    is_disabled: bool | None = None
    disability_percentage: int | None = Field(default=None, ge=0, le=100)
    is_government_employee: bool | None = None
    need: str | None = Field(
        default=None, description="What the person actually wants, in their own words"
    )

    @field_validator("state")
    @classmethod
    def _canonical_state(cls, v: str | None) -> str | None:
        if not v:
            return None
        lowered = v.strip().lower()
        for state in STATES:
            if state.lower() == lowered:
                return state
        # Tolerate the abbreviations people actually type.
        aliases = {
            "up": "Uttar Pradesh", "mp": "Madhya Pradesh", "ap": "Andhra Pradesh",
            "hp": "Himachal Pradesh", "j&k": "Jammu and Kashmir", "jk": "Jammu and Kashmir",
            "tn": "Tamil Nadu", "wb": "West Bengal", "uk": "Uttarakhand",
            "orissa": "Odisha", "pondicherry": "Puducherry", "new delhi": "Delhi",
            "ncr": "Delhi", "bangalore": "Karnataka", "bengaluru": "Karnataka",
            "mumbai": "Maharashtra", "chennai": "Tamil Nadu", "kolkata": "West Bengal",
            "hyderabad": "Telangana", "uttaranchal": "Uttarakhand",
        }
        return aliases.get(lowered, v.strip())

    @field_validator("occupation")
    @classmethod
    def _canonical_occupation(cls, v: str | None) -> str | None:
        if not v:
            return None
        lowered = v.strip().lower()
        for occ in OCCUPATIONS:
            if occ.lower() == lowered:
                return occ
        aliases = {
            "kisan": "Farmer", "farming": "Farmer", "agriculture": "Farmer",
            "labourer": "Unorganized Worker", "labour": "Unorganized Worker",
            "mazdoor": "Unorganized Worker", "daily wage": "Unorganized Worker",
            "fisherman": "Fishermen", "weaver": "Artisans, Spinners & Weavers",
            "artisan": "Artisans, Spinners & Weavers", "teacher": "Teacher / Faculty",
            "athlete": "Sportsperson", "lawyer": "Lawyer / Law Graduate / Advocate",
            "advocate": "Lawyer / Law Graduate / Advocate", "nurse": "Health Worker",
            "vendor": "Street Vendor", "hawker": "Street Vendor",
        }
        return aliases.get(lowered, v.strip())

    def known_fields(self) -> list[str]:
        return [k for k, v in self.model_dump().items() if v is not None]

    def merge(self, other: UserProfile) -> UserProfile:
        """Later turns win, but a new turn never erases what we already knew."""
        merged = self.model_dump()
        for key, value in other.model_dump().items():
            if value is not None:
                merged[key] = value
        return UserProfile(**merged)


EligibilityStatus = Literal["eligible", "not_eligible", "needs_more_info"]


class EligibilityVerdict(BaseModel):
    """Per-scheme judgement, always carrying its reasoning and its citation."""

    slug: str
    scheme_name: str
    status: EligibilityStatus
    confidence: float = Field(ge=0.0, le=1.0, default=0.5)
    met_criteria: list[str] = Field(default_factory=list)
    unmet_criteria: list[str] = Field(default_factory=list)
    missing_info: list[str] = Field(default_factory=list)
    reason: str = ""
    source_url: str = ""
    benefits: str | None = None


# --------------------------------------------------------------------------
# API contracts
# --------------------------------------------------------------------------

class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    profile: UserProfile | None = None
    top_k: int = Field(default=8, ge=1, le=20)


class Citation(BaseModel):
    slug: str
    scheme_name: str
    source_url: str
    level: str | None = None
    state: str | None = None


class AskResponse(BaseModel):
    answer: str
    citations: list[Citation] = Field(default_factory=list)
    verdicts: list[EligibilityVerdict] = Field(default_factory=list)
    profile: UserProfile = Field(default_factory=UserProfile)
    model_used: str
    latency_ms: int = 0
    retrieval: dict = Field(default_factory=dict)


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=2000)
    session_id: str | None = None
    # A caller may supply known facts directly instead of stating them in prose.
    # Merged into whatever the session has already learned, never replacing it.
    profile: UserProfile | None = None


class ChatResponse(AskResponse):
    session_id: str
    awaiting_user_input: bool = False
    questions: list[str] = Field(default_factory=list)


class SyncReport(BaseModel):
    started_at: datetime
    finished_at: datetime | None = None
    added: int = 0
    updated: int = 0
    unchanged: int = 0
    retired: int = 0
    failed: int = 0
    total_seen: int = 0
    notes: list[str] = Field(default_factory=list)


class HealthResponse(BaseModel):
    status: str
    version: str
    schemes_indexed: int
    chunks_indexed: int
    llm_provider: str | None
    last_sync: SyncReport | None = None
    checks: dict = Field(default_factory=dict)
