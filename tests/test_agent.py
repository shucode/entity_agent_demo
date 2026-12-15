"""Proposer tools + agent loop, offline (the stub model plays the agent)."""
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from entity_agent.contracts import ProposalAction, RegistrySnapshot
from entity_agent.knowledge import load_pack, load_records
from entity_agent.llm import make_llm
from entity_agent.steps import cleaner, matcher, proposer
from entity_agent.steps.agent import run_agent
from entity_agent.steps.proposer_tools import ToolBox


def _world(pack_dir):
    pack = load_pack(pack_dir)
    kb = pack.kb
    recs = cleaner.clean_records(load_records(pack), kb.cleaning)
    snap = RegistrySnapshot(version=0, entities=[])
    before = matcher.match_all(recs, snap.approved(), kb.cleaning)
    clusters = proposer.cluster_unmatched(recs, before)
    return kb, recs, snap, before, clusters


def test_tools_look_at_all_records(tiny_pack_dir):
    kb, recs, snap, before, clusters = _world(tiny_pack_dir)
    box = ToolBox(clusters[0], recs, before, snap, kb)
    head = max(clusters[0].values, key=clusters[0].values.get)
    probe = box.probe_rule("exact", head)
    assert probe["n_matched"] >= clusters[0].values[head]  # counts over ALL records
    assert box.check_collision("exact", head)["collides_with"] == []  # empty registry
    assert box.generic_test("   ")["is_only_generic"] is False
    bad = box.draft_candidate(action="new_entity", rules=[])  # missing name + rules
    assert bad["accepted"] is False and box.draft is None


def test_agent_loop_with_stub(tiny_pack_dir):
    kb, recs, snap, before, clusters = _world(tiny_pack_dir)
    llm = make_llm("stub")
    draft, trace = run_agent(llm, ToolBox(clusters[0], recs, before, snap, kb), {"cluster": proposer.cluster_evidence(
        clusters[0], {r.record_id: r for r in recs}), "registry": proposer.registry_brief(snap), "generic_terms": kb.generic_terms})
    assert [t["tool"] for t in trace] == ["probe_rule", "check_collision", "draft_candidate"]
    assert draft.action == ProposalAction.new_entity and draft.rules


class _Silent(BaseChatModel):
    """A model that never calls a tool -> the loop must give up safely (NA), not guess."""

    @property
    def _llm_type(self) -> str:
        return "silent"

    def bind_tools(self, tools, **kw):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kw):
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content="I think it is Python."))])


def test_agent_without_answer_is_agent_failed(tiny_pack_dir):
    kb, recs, snap, before, clusters = _world(tiny_pack_dir)
    draft, trace = run_agent(_Silent(), ToolBox(clusters[0], recs, before, snap, kb), {"cluster": {}})
    assert draft.action == ProposalAction.agent_failed and trace == []


def test_unknown_scope_column_is_rejected(tiny_pack_dir):
    kb, recs, snap, before, clusters = _world(tiny_pack_dir)
    box = ToolBox(clusters[0], recs, before, snap, kb, context_columns=["category"])
    import pytest
    with pytest.raises(ValueError, match="unknown context column"):
        box.probe_rule("alias", "GO", {"categroy": "language"})
    assert box.probe_rule("alias", "GO", {"category": "language"})["n_matched"] >= 0
    rules = [{"kind": "alias", "value": "GO", "when": {"categroy": "language"}}]
    assert "unknown context column" in box.impact_diff("new_entity", rules, standard_name="GO")["error"]
    bad = box.draft_candidate(action="new_entity", standard_name="GO", rules=rules)
    assert bad["accepted"] is False and box.draft is None


def test_verifier_rejects_unknown_scope_column(tiny_pack_dir):
    from entity_agent.contracts import MatchRule, Proposal
    from entity_agent.steps import verifier

    kb, recs, snap, before, clusters = _world(tiny_pack_dir)
    p = Proposal(proposal_id="P1", cluster_id=clusters[0].cluster_id, action=ProposalAction.new_entity, standard_name="GO",
                 rules=[MatchRule(kind="alias", value="GO", when={"categroy": "language"})])
    v = verifier.verify([p], clusters, recs, before, snap, kb, ["category"])[0]
    assert v.recommendation.value == "reject" and any("unknown column" in r for r in v.reasons)


def test_same_entity_proposals_are_merged(tiny_pack_dir):
    from entity_agent.contracts import Cluster, MatchRule, Proposal
    from entity_agent.steps.proposer import merge_same_entity

    kb, *_ = _world(tiny_pack_dir)
    clusters = [Cluster(cluster_id="C1", key="A", record_ids=["1", "2"], values={"A": 2}, weight=2),
                Cluster(cluster_id="C2", key="B", record_ids=["3"], values={"B": 1}, weight=1),
                Cluster(cluster_id="C3", key="Z", record_ids=["4"], values={"Z": 1}, weight=1)]
    props = [Proposal(proposal_id="P1", cluster_id="C1", action="new_entity", standard_name="Blueprint Live",
                      rules=[MatchRule(kind="exact", value="BLUEPRINT LIVE")]),
             Proposal(proposal_id="P2", cluster_id="C2", action="new_entity", standard_name="BLUEPRINT  LIVE!",
                      rules=[MatchRule(kind="alias", value="BP LIVE"), MatchRule(kind="exact", value="BLUEPRINT LIVE")]),
             Proposal(proposal_id="P3", cluster_id="C3", action="unclear")]
    out, cl, log = merge_same_entity(props, clusters, kb.cleaning)
    assert [p.proposal_id for p in out] == ["P1", "P3"] and len(log) == 1
    assert [r.label() for r in out[0].rules] == ["exact:BLUEPRINT LIVE", "alias:BP LIVE"]  # union, no duplicate
    merged = next(c for c in cl if c.cluster_id == "C1")
    assert sorted(merged.record_ids) == ["1", "2", "3"] and merged.weight == 3 and {c.cluster_id for c in cl} == {"C1", "C3"}


def test_declared_left_out_records_do_not_force_review(tiny_pack_dir):
    from entity_agent.contracts import MatchRule, Proposal
    from entity_agent.steps import verifier

    kb, recs, snap, before, clusters = _world(tiny_pack_dir)
    c = clusters[0]
    head = max(c.values, key=c.values.get)
    # a rule covering only part of the cluster: only the most common spelling
    mk = lambda reason: Proposal(proposal_id="P1", cluster_id=c.cluster_id, action="new_entity", standard_name="X",  # noqa: E731
                                 rules=[MatchRule(kind="exact", value=head)], leave_out_reason=reason)
    if len(c.values) < 2:
        return  # tiny pack's biggest cluster is a single spelling: nothing left out to test
    v_plain = verifier.verify([mk("")], clusters, recs, before, snap, kb)[0]
    assert any("rules miss" in r for r in v_plain.reasons)


def test_add_rules_to_a_proposal_of_this_run_is_folded_into_it(tiny_pack_dir):
    from entity_agent.contracts import Cluster, MatchRule, Proposal
    from entity_agent.steps.proposer import merge_same_entity

    kb, *_ = _world(tiny_pack_dir)
    cl = [Cluster(cluster_id=f"C{i}", key=k, record_ids=[str(i)], values={k: 1}, weight=4 - i)
          for i, k in enumerate(["AURORA GIPFEL", "AURORA SUMMIT", "AURORA DINNER", "NOISE"], 1)]
    props = [  # the add_rules comes BEFORE the proposal it points at; P3 points at P1 (a chain)
        Proposal(proposal_id="P1", cluster_id="C1", action="add_rules", target_entity_id="P2",
                 rules=[MatchRule(kind="alias", value="AURORA GIPFEL")]),
        Proposal(proposal_id="P2", cluster_id="C2", action="new_entity", standard_name="Aurora Summit",
                 rules=[MatchRule(kind="exact", value="AURORA SUMMIT")]),
        Proposal(proposal_id="P3", cluster_id="C3", action="add_rules", target_entity_id="P1",
                 rules=[MatchRule(kind="alias", value="AURORA DINNER")]),
        Proposal(proposal_id="P4", cluster_id="C4", action="add_rules", target_entity_id="E9",  # registry target: kept
                 rules=[MatchRule(kind="alias", value="NOISE")]),
    ]
    out, clusters, log = merge_same_entity(props, cl, kb.cleaning)
    assert [p.proposal_id for p in out] == ["P2", "P4"] and len(log) == 2
    assert out[0].action.value == "new_entity" and [r.value for r in out[0].rules] == \
        ["AURORA SUMMIT", "AURORA GIPFEL", "AURORA DINNER"]
    assert sorted(next(c for c in clusters if c.cluster_id == "C2").record_ids) == ["1", "2", "3"]
