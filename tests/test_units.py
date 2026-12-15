"""Unit tests: contracts, cleaner, matcher, registry, writer template."""
import pytest
from pydantic import ValidationError

from entity_agent.contracts import (CleanRecord, Decision, Entity, MatchRule, Proposal, ProposalAction,
                                    RegistrySnapshot, ReviewDecision, RuleKind, Status)
from entity_agent.knowledge import CleaningConfig
from entity_agent.registry import RegistryStore, apply_decisions
from entity_agent.steps.cleaner import clean_value
from entity_agent.steps.matcher import match_record
from entity_agent.steps.writer import render

CFG = CleaningConfig(replace={"&": " AND "}, remove_patterns=[r"\b\d{4}\b"], noise_terms=["new york", "x"], keep_chars="+")


def rec(value, **ctx):
    return CleanRecord(record_id="r1", raw_value=value, clean_value=clean_value(value, CFG), context=ctx)


def ent(eid, name, *rules, status=Status.approved):
    return Entity(entity_id=eid, standard_name=name, status=status, rules=list(rules))


def test_cleaner():
    assert clean_value("  Foo & Bar, 2026 — New York!! ", CFG) == "FOO AND BAR"
    assert clean_value("c++", CFG) == "C++"
    assert clean_value("X-ray", CFG) == "RAY"  # noise word removed only as a whole word
    assert clean_value("", CFG) == ""


def test_proposal_contract_checks_fields():
    with pytest.raises(ValidationError):
        Proposal(proposal_id="P1", cluster_id="C1", action=ProposalAction.new_entity, rules=[])
    with pytest.raises(ValidationError):
        Proposal(proposal_id="P1", cluster_id="C1", action=ProposalAction.add_rules,
                 rules=[MatchRule(kind=RuleKind.alias, value="A")])
    Proposal(proposal_id="P1", cluster_id="C1", action=ProposalAction.unclear)  # a human decides: no rules needed
    with pytest.raises(ValidationError):  # not_entity needs its kind
        Proposal(proposal_id="P1", cluster_id="C1", action=ProposalAction.not_entity, rules=[MatchRule(kind=RuleKind.exact, value="TBD")])


def test_matcher_precedence_context_and_ambiguity():
    a = ent("E1", "ALPHA", MatchRule(kind=RuleKind.alias, value="AL"))
    b = ent("E2", "BETA", MatchRule(kind=RuleKind.alias, value="AL", when={"kind": "b"}))
    c = ent("E3", "GAMMA", MatchRule(kind=RuleKind.pattern, value=r"^ALPHA"))
    assert match_record(rec("Alpha"), [a, c], CFG).entity_id == "E1"  # exact beats pattern
    assert match_record(rec("Alphabet"), [a, c], CFG).entity_id == "E3"
    assert match_record(rec("al", kind="b"), [a, b], CFG).entity_id == "E2"  # scoped beats unscoped
    assert match_record(rec("al", kind="z"), [a, b], CFG).entity_id == "E1"
    d = ent("E4", "DELTA", MatchRule(kind=RuleKind.alias, value="AL"))
    res = match_record(rec("al"), [a, d], CFG)
    assert res.entity_id is None and res.method == "ambiguous" and res.candidates == ["E1", "E4"]


def test_registry_versions_and_rollback(tmp_path):
    store = RegistryStore(tmp_path / "reg")
    assert store.load().version == 0 and store.versions() == []
    p = Proposal(proposal_id="P1", cluster_id="C1", action=ProposalAction.new_entity, standard_name="ALPHA",
                 rules=[MatchRule(kind=RuleKind.alias, value="AL")])
    q = Proposal(proposal_id="P2", cluster_id="C2", action=ProposalAction.new_entity, standard_name="JUNK",
                 rules=[MatchRule(kind=RuleKind.exact, value="JUNK")])
    snap, _ = apply_decisions(store.load(), [p, q], [
        ReviewDecision(proposal_id="P1", decision=Decision.approve, reviewer="test-reviewer"),
        ReviewDecision(proposal_id="P2", decision=Decision.reject, reviewer="test-reviewer", note="noise"),
    ])
    v1 = store.save(snap)
    assert v1.version == 1  # v0 = empty registry; first save is v0001
    assert [(e.standard_name, e.status) for e in v1.entities] == [("ALPHA", Status.approved), ("JUNK", Status.not_used)]
    assert [e.entity_id for e in v1.approved()] == ["E0001"]
    v2 = store.rollback(0)
    assert v2.version == 2 and store.versions() == [1, 2] and v2.entities == []


def test_render_optional_parts():
    e = ent("E1", "ALPHA")
    e.attributes = {"kind": "x"}
    r = rec("alpha", city="Paris")
    assert render("{standard_name}[ : {ctx.city}]", e, r) == "ALPHA : Paris"
    assert render("{standard_name}[ : {ctx.missing}][ ({attr.kind})]", e, r) == "ALPHA (x)"


def test_scoped_rule_on_own_name_is_not_bypassed():
    # found by the first live-LLM run: entity "GO" scoped to kind=lang must not match a bare "go" elsewhere
    go = ent("E1", "Go", MatchRule(kind=RuleKind.exact, value="GO", when={"kind": "lang"}))
    assert match_record(rec("go", kind="lang"), [go], CFG).entity_id == "E1"
    assert match_record(rec("go", kind="errand"), [go], CFG).entity_id is None
