"""Graph state.

`profile` is the field that makes this an agent rather than a pipeline: it
accumulates across turns, so the answer to "aur aapki age?" is merged into what
was already known instead of restarting the conversation.
"""

from __future__ import annotations

from typing import Literal, TypedDict

from pydantic import BaseModel, Field

from app.models import (
    Caste,
    EmploymentStatus,
    Gender,
    MaritalStatus,
    OccupationName,
    Residence,
    StateName,
    UserProfile,
)

Intent = Literal["find_schemes", "scheme_info", "general"]


class ProfileExtraction(BaseModel):
    """What the extractor pulls out of one user message.

    Flat rather than nesting `UserProfile`, because a flat schema with typed
    enums is markedly more reliable to fill under tool-calling - especially on
    the small model this node deliberately runs on.
    """

    intent: Intent = Field(description="What the user is trying to do")
    search_query_en: str = Field(
        default="", description="Clean English search query capturing their need"
    )
    need: str | None = Field(default=None, description="What they want, in their own words")

    age: int | None = Field(default=None, ge=0, le=120)
    gender: Gender | None = None
    state: StateName | None = None
    caste: Caste | None = None
    annual_income: int | None = Field(default=None, ge=0)
    occupation: OccupationName | None = None
    education: str | None = None
    residence: Residence | None = None
    marital_status: MaritalStatus | None = None
    employment_status: EmploymentStatus | None = None
    is_student: bool | None = None
    is_bpl: bool | None = None
    is_minority: bool | None = None
    is_disabled: bool | None = None
    disability_percentage: int | None = Field(default=None, ge=0, le=100)
    is_government_employee: bool | None = None

    def to_profile(self) -> UserProfile:
        data = self.model_dump(exclude={"intent", "search_query_en"})
        return UserProfile(**data)


class SchemeVerdict(BaseModel):
    """One scheme judged against one profile.

    **Field order is load-bearing.** The local runtime constrains generation to
    this schema, so the model emits properties in declaration order - which
    means declaration order *is* reasoning order. `status` used to sit second,
    and the model duly picked a verdict before it had articulated a single
    criterion, then left the evidence lists empty to match. One reply literally
    read "The profile meets all stated criteria: resident of Bihar, 65 years
    old, Below Poverty Line" while carrying status `needs_more_info`.

    So the evidence fields come first and `status` is emitted last: work out
    what the text requires, check it against the profile, and only then commit
    to a verdict. It is chain-of-thought expressed through the schema rather
    than through the prompt, which is the one place a constrained decoder
    cannot ignore it.
    """

    slug: str
    status: Literal["eligible", "not_eligible", "needs_more_info"]
    confidence: float = Field(ge=0.0, le=1.0, default=0.5)
    met_criteria: list[str] = Field(default_factory=list)
    unmet_criteria: list[str] = Field(default_factory=list)
    missing_info: list[str] = Field(default_factory=list)
    reason: str = ""


class VerdictBatch(BaseModel):
    verdicts: list[SchemeVerdict] = Field(default_factory=list)


class AgentState(TypedDict, total=False):
    """Everything here is plain JSON - dicts, lists and scalars, no custom types.

    The graph is checkpointed, and a checkpoint holding `Scheme` and
    `RetrievalResult` objects is a checkpoint that only this exact build of this
    exact codebase can read. Keeping state JSON-native means the retrieval
    payload stays small, LangGraph does not warn about unregistered types, and
    swapping MemorySaver for a SQLite or Redis checkpointer needs no changes at
    all. Rich objects are rebuilt at the node boundary where they are needed.
    """

    # input
    user_message: str
    session_id: str
    force_search: bool   # caller supplied a structured profile; skip small talk

    # accumulated across turns
    profile: dict            # UserProfile.model_dump()
    history: list[dict]
    turn: int
    asked_about: list[str]

    # this turn
    intent: Intent
    search_query: str
    shortlist: list[dict]    # SchemeCard-shaped, see nodes.retrieve_node
    retrieval_diagnostics: dict
    verdicts: list[dict]     # EligibilityVerdict.model_dump()
    answer: str
    questions: list[str]
    awaiting_input: bool
    models_used: list[str]
    errors: list[str]
