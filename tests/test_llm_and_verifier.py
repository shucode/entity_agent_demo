from entity_agent.contracts import (Cluster, MatchRule, Proposal, ProposalAction, Recommendation,
                                    RegistrySnapshot, RuleKind)
from entity_agent.knowledge import KnowledgeBase
from entity_agent.llm import StubChatModel, ask_structured, make_llm
from entity_agent.steps.cleaner import clean_records
from entity_agent.steps.matcher import BorderlineAnswer, borderline, match_all
from entity_agent.steps.verifier import verify
from entity_agent.contracts import Record
from test_units import ent

KB = KnowledgeBase(domain="t", generic_terms=["thing"])


def recs(*values, ctx=None):
    return clean_records([Record(record_id=str(i), raw_value=v, context=ctx or {}) for i, v in enumerate(values)], KB.cleaning)


def test_ask_structured_retries_once_on_bad_json():
    replies = iter([{"oops": 1}, {"same_entity": True, "reason": "ok"}])
    llm = StubChatModel(handlers={"t": lambda p: next(replies)}, calls=[])
    ans = ask_structured(llm, "t", "say yes", {"x": 1}, BorderlineAnswer)
    assert ans.same_entity and llm.calls == ["t", "t"]


def test_borderline_asks_llm_only_for_close_values():
    rs = recs("ALPHAX", "ZZZ")
    entities = [ent("E1", "ALPHA")]
    res = borderline(rs, match_all(rs, entities, KB.cleaning), entities, KB.cleaning, make_llm("stub"), 85)
    assert res[0].entity_id is None and res[0].candidates == ["E1"]  # 90.9 similarity < stub's 92 -> no
    assert res[1].candidates == []  # not close: no LLM call


def test_verifier_impact_and_rules():
    rs = recs("ALPHA", "AL", "BETA", "THING", ctx={"k": "v"})
    approved = [ent("E1", "ALPHA")]
    snap = RegistrySnapshot(version=1, entities=approved)
    before = match_all(rs, approved, KB.cleaning)
    cl = [Cluster(cluster_id="C1", key="AL", record_ids=["1"], values={"AL": 1}, weight=1),
          Cluster(cluster_id="C2", key="THING", record_ids=["3"], values={"THING": 1}, weight=1)]
    props = [
        # a context-scoped rule beats E1's unscoped exact name -> takes record 0 -> review
        Proposal(proposal_id="P1", cluster_id="C1", action=ProposalAction.new_entity, standard_name="ALBERT",
                 rules=[MatchRule(kind=RuleKind.alias, value="AL", when={"k": "v"}),
                        MatchRule(kind=RuleKind.alias, value="ALPHA", when={"k": "v"})]),
        # a pattern can't steal: E1's exact name ranks higher -> only gains its own cluster -> accept
        Proposal(proposal_id="P4", cluster_id="C1", action=ProposalAction.new_entity, standard_name="ALBERT",
                 rules=[MatchRule(kind=RuleKind.pattern, value="^AL")]),
        Proposal(proposal_id="P2", cluster_id="C2", action=ProposalAction.new_entity, standard_name="THING",
                 rules=[MatchRule(kind=RuleKind.exact, value="THING")]),
        Proposal(proposal_id="P3", cluster_id="C1", action=ProposalAction.new_entity, standard_name="X",
                 rules=[MatchRule(kind=RuleKind.pattern, value="(")]),
    ]
    v = {x.proposal_id: x for x in verify(props, cl, rs, before, snap, KB)}
    assert v["P1"].recommendation == Recommendation.review and v["P1"].impact.switched == ["0"]
    assert v["P4"].recommendation == Recommendation.accept and v["P4"].impact.gained == ["1"]
    assert v["P2"].recommendation == Recommendation.reject  # generic word only
    assert v["P3"].recommendation == Recommendation.reject  # invalid regex
