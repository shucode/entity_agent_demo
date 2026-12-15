"""Matcher (code + one LLM call for borderline cases).

1. Rules: every APPROVED entity matches its own standard name (exact) plus its
   explicit rules. Ranking when several fire:
     context-scoped beats unscoped, then exact > alias > pattern.
   If the best tier contains two different entities -> `ambiguous`, left NA
   (principle: precision over coverage -- NA beats a wrong name).
   Empty values are NA (`empty`). A record no entity rule names but an approved
   non-entity rule does is NA with method `non_entity` (a human already said
   "not an entity"); it is not sent to the Proposer again.
2. Borderline (optional, only when an LLM is given): for a record no rule
   matched, find the closest known spelling with rapidfuzz. If it is close but
   not equal (score in [threshold, 100)), ask the LLM one yes/no question.
"""
from __future__ import annotations

import re
from functools import lru_cache

from langchain_core.language_models.chat_models import BaseChatModel
from pydantic import BaseModel
from rapidfuzz import fuzz, process

from ..contracts import CleanRecord, Entity, MatchResult, MatchRule, NonEntity, RuleKind
from ..knowledge import CleaningConfig
from .cleaner import clean_value

_KIND_RANK = {RuleKind.exact: 3, RuleKind.alias: 2, RuleKind.pattern: 1}


@lru_cache(maxsize=4096)
def _compiled(pattern: str) -> re.Pattern[str]:
    return re.compile(pattern, re.IGNORECASE)


def entity_rules(e: Entity) -> list[MatchRule]:
    """Explicit rules + an implicit exact rule on the standard name.

    The implicit rule is skipped when an explicit exact/alias rule already covers
    the same value -- otherwise an unscoped name rule would bypass a `when` scope
    (e.g. a bare word that only counts in one context).
    """
    def norm(s: str) -> str:
        return " ".join(s.upper().split())

    covered = any(r.kind != RuleKind.pattern and norm(r.value) == norm(e.standard_name) for r in e.rules)
    return list(e.rules) if covered else [MatchRule(kind=RuleKind.exact, value=e.standard_name), *e.rules]


def rule_fires(rule: MatchRule, rec: CleanRecord, cfg: CleaningConfig) -> bool:
    for field, want in rule.when.items():
        if rec.context.get(field, "").strip().upper() != want.strip().upper():
            return False
    if rule.kind == RuleKind.pattern:
        return bool(_compiled(rule.value).search(rec.clean_value))
    return rec.clean_value == clean_value(rule.value, cfg)


def match_record(rec: CleanRecord, entities: list[Entity], cfg: CleaningConfig,
                 non_entities: list[NonEntity] | None = None) -> MatchResult:
    """Rules-only match of one record against the given (approved) entities, then known non-entities."""
    if not rec.clean_value.strip():
        return MatchResult(record_id=rec.record_id, method="empty")
    hits: list[tuple[tuple[int, int], Entity, MatchRule]] = []
    for e in entities:
        for r in entity_rules(e):
            if rule_fires(r, rec, cfg):
                hits.append(((1 if r.when else 0, _KIND_RANK[r.kind]), e, r))
    if not hits:
        for ne in non_entities or []:
            r = next((r for r in ne.rules if rule_fires(r, rec, cfg)), None)
            if r is not None:
                return MatchResult(record_id=rec.record_id, rule=r.label(), method="non_entity", candidates=[ne.non_entity_id])
        return MatchResult(record_id=rec.record_id)
    best = max(h[0] for h in hits)
    top = [h for h in hits if h[0] == best]
    ids = sorted({h[1].entity_id for h in top})
    if len(ids) > 1:
        return MatchResult(record_id=rec.record_id, method="ambiguous", candidates=ids)
    _, e, r = top[0]
    return MatchResult(record_id=rec.record_id, entity_id=e.entity_id, rule=r.label(), method="rule")


def match_all(recs: list[CleanRecord], entities: list[Entity], cfg: CleaningConfig,
              non_entities: list[NonEntity] | None = None) -> list[MatchResult]:
    return [match_record(r, entities, cfg, non_entities) for r in recs]


SETTLED_NA = ("empty", "non_entity")  # NA already explained: never clustered or proposed


def needs_proposal(m: MatchResult) -> bool:
    return m.entity_id is None and m.method not in SETTLED_NA


# ---------------------------------------------------------------------------
# Borderline LLM check
# ---------------------------------------------------------------------------
class BorderlineAnswer(BaseModel):
    same_entity: bool
    reason: str


BORDERLINE_INSTRUCTIONS = (
    "Decide whether the record refers to the known entity. Say true only if the record's own text "
    "is a spelling variant, abbreviation or translation of the entity's name. Context fields alone "
    "are not proof. When unsure, answer false (leaving a record unnamed is better than a wrong name)."
)


def borderline(
    recs: list[CleanRecord],
    results: list[MatchResult],
    entities: list[Entity],
    cfg: CleaningConfig,
    llm: BaseChatModel,
    threshold: float,
) -> list[MatchResult]:
    from ..llm import ask_structured

    # candidate spellings: standard names + unscoped exact/alias rules (scoped rules need their context)
    spellings: list[tuple[str, Entity]] = []
    for e in entities:
        for r in entity_rules(e):
            if r.kind != RuleKind.pattern and not r.when:
                spellings.append((clean_value(r.value, cfg), e))
    if not spellings:
        return results
    choices = [s for s, _ in spellings]
    out = []
    for rec, res in zip(recs, results):
        if res.method != "none" or not rec.clean_value:
            out.append(res)
            continue
        best = process.extractOne(rec.clean_value, choices, scorer=fuzz.token_sort_ratio)
        if best is None or not (threshold <= best[1] < 100):
            out.append(res)
            continue
        spelling, score, idx = best
        ent = spellings[idx][1]
        ans = ask_structured(
            llm,
            "judge_borderline",
            BORDERLINE_INSTRUCTIONS,
            {"record_value": rec.clean_value, "record_context": rec.context, "entity": ent.standard_name,
             "closest_known_spelling": spelling, "similarity": round(score, 1)},
            BorderlineAnswer,
        )
        if ans.same_entity:
            out.append(MatchResult(record_id=rec.record_id, entity_id=ent.entity_id,
                                   rule=f"llm:{spelling}", method="llm_borderline", candidates=[ent.entity_id]))
        else:
            out.append(res.model_copy(update={"candidates": [ent.entity_id]}))
    return out
