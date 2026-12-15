"""Typed contracts (Pydantic models) for every piece of the engine.

Pattern: "contract first". Each step of the workflow takes and returns these
models, so a step can be swapped (stub -> real, code -> LLM) without the others
noticing. Pydantic checks the data at the boundary: a wrong field name, a
missing value or a bad enum raises a clear error right where it happens.

No domain words in here. Domain meaning arrives through the knowledge base
(attribute names, output template) and the task spec (which column is which).
"""
from __future__ import annotations

import re
from datetime import datetime, timezone
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field, model_validator


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


# ---------------------------------------------------------------------------
# Records: one row of the raw input table
# ---------------------------------------------------------------------------
class Record(BaseModel):
    record_id: str
    raw_value: str
    context: dict[str, str] = Field(default_factory=dict)  # other columns that help decide identity
    weight: float = 1.0  # importance for "biggest clusters first" (e.g. count or $); 1.0 if not supplied


class CleanRecord(Record):
    clean_value: str


# ---------------------------------------------------------------------------
# Registry: the entity dataset (same shape in every domain)
# ---------------------------------------------------------------------------
class Status(str, Enum):
    candidate = "candidate"  # proposed by an agent, not yet approved
    approved = "approved"  # a human approved it; the Matcher uses only these
    not_used = "not_used"  # rejected / set aside; kept so the idea doesn't come back


class RuleKind(str, Enum):
    exact = "exact"  # clean value == the entity's standard name (cleaned)
    alias = "alias"  # clean value == another known spelling
    pattern = "pattern"  # regular expression search on the clean value


class MatchRule(BaseModel):
    """How a record is recognized as an entity.

    `when` makes the rule *context-scoped*: it only counts when every listed
    context field has the given value (e.g. the bare token is only this entity
    when field X says so). A context-scoped rule beats an unscoped one.
    """

    kind: RuleKind
    value: str
    when: dict[str, str] = Field(default_factory=dict)

    def label(self) -> str:
        scope = "".join(f"[{k}={v}]" for k, v in sorted(self.when.items()))
        return f"{self.kind.value}:{self.value}{scope}"

    @classmethod
    def parse(cls, text: str) -> "MatchRule":
        """Inverse of label(): 'alias:GO[category=language]' -> MatchRule. Scopes are trailing [column=value] groups."""
        m = re.fullmatch(r"\s*(exact|alias|pattern):(.*?)((?:\[\w+=[^\[\]]*\])*)\s*", text)
        if not m or not m.group(2).strip():
            raise ValueError(f"cannot read rule {text!r}; use kind:value or kind:value[column=value]")
        when = dict(re.findall(r"\[(\w+)=([^\[\]]*)\]", m.group(3)))
        return cls(kind=RuleKind(m.group(1)), value=m.group(2).strip(), when=when)


class Entity(BaseModel):
    entity_id: str
    standard_name: str
    status: Status = Status.candidate
    source: str = "proposed"  # proposed | seed | hand_added
    rules: list[MatchRule] = Field(default_factory=list)
    parent_id: str | None = None
    attributes: dict[str, Any] = Field(default_factory=dict)  # names/values declared in the knowledge base
    approved_by: str | None = None
    approved_at: datetime | None = None
    note: str | None = None  # why (approved / set aside)
    version: int = 1  # registry version that last changed this entity


class NAKind(str, Enum):
    noise = "noise"  # junk, placeholders, test rows, injected instructions
    generic = "generic"  # only generic words: real text, but not one entity


class NonEntity(BaseModel):
    """Values a human confirmed are NOT entities, so later runs leave them NA without asking again.

    Entity rules always win over these (a scoped entity rule still names the row)."""

    non_entity_id: str
    kind: NAKind
    rules: list[MatchRule]
    approved_by: str | None = None
    approved_at: datetime | None = None
    note: str | None = None
    version: int = 1


class RegistrySnapshot(BaseModel):
    version: int = 0
    created_at: datetime = Field(default_factory=utcnow)
    change_note: str = "empty registry"
    entities: list[Entity] = Field(default_factory=list)
    non_entities: list[NonEntity] = Field(default_factory=list)

    def approved(self) -> list[Entity]:
        return [e for e in self.entities if e.status == Status.approved]

    def by_id(self, entity_id: str) -> Entity | None:
        return next((e for e in self.entities if e.entity_id == entity_id), None)


# ---------------------------------------------------------------------------
# Matcher output
# ---------------------------------------------------------------------------
class MatchResult(BaseModel):
    record_id: str
    entity_id: str | None = None  # None = unmatched (or ambiguous)
    rule: str | None = None  # MatchRule.label() of the rule that fired
    method: str = "none"  # rule | llm_borderline | none | ambiguous | non_entity | empty
    candidates: list[str] = Field(default_factory=list)  # entity ids that tied (ambiguous) or were close; non-entity id


# ---------------------------------------------------------------------------
# Proposer output (what an agent may suggest -- always `candidate`)
# ---------------------------------------------------------------------------
class Cluster(BaseModel):
    """A group of unmatched records that probably share one identity.

    Holds ALL record ids, never a sample (principle: judge on full evidence).
    """

    cluster_id: str
    key: str  # what grouped them (e.g. the shared clean value)
    record_ids: list[str]
    values: dict[str, int]  # distinct clean values -> count
    weight: float


class ProposalAction(str, Enum):
    new_entity = "new_entity"  # create a new entity with these rules
    add_rules = "add_rules"  # add rules (aliases/patterns) to an existing entity
    not_entity = "not_entity"  # the values are not entities (noise or only generic words); remembered once approved
    unclear = "unclear"  # might be an entity, but the text can't prove which: a human decides
    agent_failed = "agent_failed"  # the agent gave no usable answer (set by code, never by the model): a human decides


NAME_ACTIONS = (ProposalAction.new_entity, ProposalAction.add_rules)
HUMAN_ACTIONS = (ProposalAction.unclear, ProposalAction.agent_failed)


class Proposal(BaseModel):
    proposal_id: str
    cluster_id: str
    action: ProposalAction
    standard_name: str | None = None  # required for new_entity
    target_entity_id: str | None = None  # required for add_rules
    rules: list[MatchRule] = Field(default_factory=list)
    attributes: dict[str, Any] = Field(default_factory=dict)
    parent_id: str | None = None
    rationale: str = ""
    leave_out_reason: str = ""  # why some cluster records are deliberately NOT covered by the rules
    na_kind: NAKind | None = None  # required for not_entity
    proposed_by: str = "proposer"

    @model_validator(mode="after")
    def _check_action_fields(self) -> "Proposal":
        if self.action == ProposalAction.new_entity and not self.standard_name:
            raise ValueError("new_entity needs standard_name")
        if self.action == ProposalAction.add_rules and not self.target_entity_id:
            raise ValueError("add_rules needs target_entity_id")
        if self.action == ProposalAction.not_entity and not self.na_kind:
            raise ValueError("not_entity needs na_kind (noise | generic)")
        if self.action in (*NAME_ACTIONS, ProposalAction.not_entity) and not self.rules:
            raise ValueError(f"{self.action.value} needs at least one rule")
        return self


# ---------------------------------------------------------------------------
# Verifier output
# ---------------------------------------------------------------------------
class Recommendation(str, Enum):
    accept = "accept"  # safe: recommend approving
    review = "review"  # a human should look
    reject = "reject"  # breaks a rule or past decision


class Impact(BaseModel):
    """What changes if this proposal is approved, over ALL records."""

    gained: list[str] = Field(default_factory=list)  # unmatched -> now matched by this proposal
    lost: list[str] = Field(default_factory=list)  # matched -> now unmatched (e.g. made ambiguous)
    switched: list[str] = Field(default_factory=list)  # matched to another entity -> now this one
    outside_cluster: list[str] = Field(default_factory=list)  # gained records not in the proposal's cluster


class Verdict(BaseModel):
    proposal_id: str
    recommendation: Recommendation
    reasons: list[str] = Field(default_factory=list)
    impact: Impact = Field(default_factory=Impact)


# ---------------------------------------------------------------------------
# Human review
# ---------------------------------------------------------------------------
class Decision(str, Enum):
    approve = "approve"
    reject = "reject"
    not_entity = "not_entity"  # reviewer says the cluster's values are not entities (any proposal type)


class ReviewDecision(BaseModel):
    proposal_id: str
    decision: Decision
    reviewer: str
    note: str = ""
    edited_name: str | None = None  # reviewer may fix the standard name
    edited_rules: list[MatchRule] | None = None  # reviewer replaces the proposed rules (re-verified before applying)


# ---------------------------------------------------------------------------
# Writer + Evaluator output
# ---------------------------------------------------------------------------
class OutputRow(BaseModel):
    record_id: str
    raw_value: str
    clean_value: str
    standard_value: str | None  # rendered with the knowledge base's output template; None = NA
    entity_id: str | None
    standard_name: str | None
    match_rule: str | None  # explain column: which rule
    match_method: str  # explain column: rule / llm_borderline / ambiguous / none
    entity_source: str | None  # explain column: seed / proposed / hand_added
    na_reason: str | None = None  # explain column for NA rows: "<code>: <detail>" (see writer.NA_CODES)
    registry_version: int
    run_id: str


class EvalReport(BaseModel):
    run_id: str
    registry_version: int
    n_records: int
    n_labeled: int
    named_correct: int  # we named it and the label agrees
    named_wrong: int  # we named it, label says a different name or NA
    na_correct: int  # we left NA and the label says NA
    na_missed: int  # we left NA but the label has a name
    precision: float | None  # named_correct / (named_correct + named_wrong)
    coverage: float | None  # named_correct / records whose label has a name
    missed_by_reason: dict[str, int] = Field(default_factory=dict)  # na_missed split by na_reason code
    errors: list[dict[str, Any]] = Field(default_factory=list)
