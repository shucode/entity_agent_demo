"""Separate NA scenarios: not_entity (remembered), unclear / agent_failed (a human decides), empty, with an
na_reason on every NA output row, and known negative cases fed back to the agent."""
import csv

from entity_agent.cli import main
from entity_agent.contracts import (Decision, Entity, MatchRule, NAKind, NonEntity, Proposal, ProposalAction,
                                    RegistrySnapshot, ReviewDecision, Status)
from entity_agent.graph import load_state
from entity_agent.knowledge import load_pack
from entity_agent.registry import RegistryStore
from entity_agent.steps import matcher, proposer, review
from entity_agent.steps.proposer_tools import ToolBox
from test_agent import _world


def _rows(path):
    return list(csv.DictReader(open(path, encoding="utf-8-sig")))


def _save(path, rows):
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def test_not_entity_is_reviewed_remembered_and_explained(tiny_pack_dir, tmp_path):
    work = tmp_path / "work"
    assert main(["--work", str(work), "run", str(tiny_pack_dir)]) == 0
    run1 = sorted((work / "tiny" / "runs").iterdir())[-1]
    packet = _rows(run1 / "review_packet.csv")
    assert not any(r["values"].startswith(" (") for r in packet)  # the empty value is never proposed
    # reviewer: the errand "go" row is not an entity either (decision not_entity works on any proposal)
    for r in packet:
        if r["standard_name"] == "GO":
            r["decision"], r["edited_rules"] = "not_entity", "exact:GO[category=errand]"
    _save(run1 / "review_packet.csv", packet)
    assert main(["--work", str(work), "apply", str(run1), "--reviewer", "test-reviewer", "--accept-recommended"]) == 0

    snap = RegistryStore(work / "tiny" / "registry").load()
    assert [r.label() for ne in snap.non_entities for r in ne.rules] == ["exact:GO[category=errand]"]
    out = {r["record_id"]: r for r in _rows(run1 / "output.csv")}
    assert out["11"]["na_reason"] == "empty"  # "???"
    assert out["12"]["na_reason"] == "empty"  # "Programming Language" is a noise term -> empty after cleaning
    assert out["10"]["na_reason"].startswith("not_entity:")  # "go", category=errand
    assert all(r["na_reason"] == "" for r in out.values() if r["standard_value"])  # named rows have no NA reason
    assert all(r["na_reason"] for r in out.values() if not r["standard_value"])  # every NA row says why

    # next run: known non-entities are settled NA, not re-proposed; the agent is shown them as negative cases
    assert main(["--work", str(work), "run", str(tiny_pack_dir)]) == 0
    s2 = load_state(sorted((work / "tiny" / "runs").iterdir())[-1])
    m = {x.record_id: x for x in s2.matches}
    assert m["10"].method == "non_entity" and m["12"].method == "empty"
    assert not any("10" in c.record_ids or "12" in c.record_ids for c in s2.clusters)
    pack = load_pack(tiny_pack_dir)
    assert len(proposer.known_not_entities(snap, pack.kb)) == len(snap.non_entities) + len(pack.kb.not_entity_examples)


def test_entity_rule_beats_non_entity_rule(tiny_pack_dir):
    kb, recs, snap, before, clusters = _world(tiny_pack_dir)
    ne = [NonEntity(non_entity_id="N0001", kind=NAKind.generic, rules=[MatchRule(kind="exact", value="GO")])]
    ent = [Entity(entity_id="E1", standard_name="Go", status=Status.approved,
                  rules=[MatchRule(kind="exact", value="GO", when={"category": "language"})])]
    res = {m.record_id: m for m in matcher.match_all(recs, ent, kb.cleaning, ne)}
    assert res["8"].entity_id == "E1"  # scoped entity rule wins
    assert res["10"].method == "non_entity"  # errand row: only the non-entity rule fires


def test_unclear_needs_a_human_who_can_name_it(tiny_pack_dir):
    kb, recs, snap, before, clusters = _world(tiny_pack_dir)
    c = next(c for c in clusters if "C++" in c.values)
    p = Proposal(proposal_id="P1", cluster_id=c.cluster_id, action=ProposalAction.unclear, rationale="can't tell")
    from entity_agent.steps.verifier import verify
    assert verify([p], clusters, recs, before, snap, kb, ["category"])[0].recommendation.value == "review"
    # approve without a name -> stays pending
    d = ReviewDecision(proposal_id="P1", decision=Decision.approve, reviewer="test-reviewer")
    _, ds, log, back = review.apply_edits([p], [d], clusters, recs, before, snap, kb, ["category"])
    assert back == ["P1"] and not ds
    # approve with a name + rules -> becomes a verified new_entity
    d = d.model_copy(update={"edited_name": "C++", "edited_rules": [MatchRule(kind="exact", value="C++")]})
    props, ds, log, back = review.apply_edits([p], [d], clusters, recs, before, snap, kb, ["category"])
    assert not back and props[0].action == ProposalAction.new_entity and props[0].standard_name == "C++"


def test_agent_cannot_claim_failure_and_not_entity_defaults_to_cluster_values(tiny_pack_dir):
    kb, recs, snap, before, clusters = _world(tiny_pack_dir)
    c = clusters[0]
    box = ToolBox(c, recs, before, snap, kb)
    assert box.draft_candidate(action="agent_failed")["accepted"] is False
    assert box.draft_candidate(action="not_entity")["accepted"] is False  # needs na_kind
    assert box.draft_candidate(action="not_entity", na_kind="noise")["accepted"] is True
    assert {r.value for r in box.draft.rules} == {v for v in c.values if v.strip()}


def test_search_registry_shows_similar_known_non_entities(tiny_pack_dir):
    kb, recs, _, before, clusters = _world(tiny_pack_dir)
    snap = RegistrySnapshot(non_entities=[NonEntity(non_entity_id="N0001", kind=NAKind.noise,
                                                    rules=[MatchRule(kind="exact", value="TBD")])])
    hit = ToolBox(clusters[0], recs, before, snap, kb).search_registry("T.B.D.")["known_not_entities_similar"]
    assert hit and hit[0]["non_entity_id"] == "N0001"


def test_llm_error_on_one_cluster_is_agent_failed_not_a_crash(tiny_pack_dir):
    from entity_agent.llm import StubChatModel

    class _Broken(StubChatModel):
        def _generate(self, messages, stop=None, run_manager=None, **kw):
            raise RuntimeError("429 Too Many Requests")

    kb, recs, snap, before, clusters = _world(tiny_pack_dir)
    assert len(clusters) > proposer.MAX_FAILURES_IN_A_ROW
    props, log = proposer.propose(clusters, recs, snap, kb, _Broken(), 10, before=before)
    assert {p.action for p in props} == {ProposalAction.agent_failed} and "429" in props[0].rationale
    assert len(props) < len(clusters)  # it stops asking a service that keeps refusing
    assert any(line.startswith("stopped after 3 LLM failures") for line in log)


def test_generic_only_cluster_is_answered_by_code_without_llm(tiny_pack_dir):
    from entity_agent.contracts import Cluster
    from entity_agent.llm import StubChatModel

    kb, recs, snap, before, _ = _world(tiny_pack_dir)
    c = Cluster(cluster_id="C9", key="CODE", record_ids=["1"], values={"CODE": 1, "SCRIPT CODE": 1}, weight=2)
    llm = StubChatModel()
    props, log = proposer.propose([c], recs, snap, kb, llm, 10, before=before)
    assert props[0].action == ProposalAction.not_entity and props[0].na_kind == NAKind.generic
    assert props[0].proposed_by == "code" and llm.calls == []
    assert log[0].startswith("LLM requests: 0 for 0 cluster(s); 1 cluster(s) answered by code")


def test_requests_are_counted_and_first_checks_are_precomputed(tiny_pack_dir):
    from entity_agent.llm import StubChatModel

    kb, recs, snap, before, clusters = _world(tiny_pack_dir)
    checks = ToolBox(clusters[0], recs, before, snap, kb).first_checks()
    head = max(clusters[0].values, key=clusters[0].values.get)
    assert {"search_registry", "generic_test", "probe_exact", "collisions_exact"} <= set(checks[head])
    props, log = proposer.propose(clusters[:2], recs, snap, kb, StubChatModel(), 10, before=before)
    # C0001 (PYTHON) is easy -> 1 batch request; C0002 is flagged (JAVA is short) -> agent, 3 stub turns
    assert log[0] == "LLM requests: 4 for 2 cluster(s); 0 cluster(s) answered by code, 1 in batches, 1 by the agent"


def test_risky_clusters_skip_the_batch(tiny_pack_dir):
    kb, recs, snap, before, clusters = _world(tiny_pack_dir)
    recs_by_id = {r.record_id: r for r in recs}
    flags = {c.cluster_id: proposer.risk_flags(c, ToolBox(c, recs, before, snap, kb).first_checks(), recs_by_id, [])
             for c in clusters}
    assert flags["C0001"] == [] and any("short" in f for f in flags["C0004"])  # PYTHON easy; GO may be a word


def test_batch_answer_reaching_outside_its_cluster_goes_to_the_agent(tiny_pack_dir):
    from entity_agent.llm import StubChatModel

    class _Greedy(StubChatModel):  # batch answer with a pattern that also grabs other clusters' records
        def _generate(self, messages, stop=None, run_manager=None, **kw):
            import json as _j
            from langchain_core.messages import AIMessage
            from langchain_core.outputs import ChatGeneration, ChatResult
            if "TASK: propose_batch" in str(messages[0].content):
                p = _j.loads(str(messages[1].content))
                ans = [{"cluster_id": c["cluster_id"], "action": "new_entity", "standard_name": "ANY",
                        "rules": [{"kind": "pattern", "value": ".+"}]} for c in p["clusters"]]
                return ChatResult(generations=[ChatGeneration(message=AIMessage(content=_j.dumps({"answers": ans})))])
            return super()._generate(messages, stop, run_manager, **kw)

    kb, recs, snap, before, clusters = _world(tiny_pack_dir)
    props, log = proposer.propose(clusters[:1], recs, snap, kb, _Greedy(), 10, before=before)
    assert props[0].proposed_by == "proposer" and props[0].standard_name != "ANY"  # the agent answered instead
    assert any("outside this cluster" in line for line in log)


def test_draft_candidate_checks_the_rules_itself(tiny_pack_dir):
    kb, recs, snap, before, clusters = _world(tiny_pack_dir)
    go = next(c for c in clusters if "GOLANG" in c.values)  # 'exact GO' would also name the GO records elsewhere
    box = ToolBox(go, recs, before, snap, kb, ["category"])
    draft = {"action": "new_entity", "standard_name": "GO", "rules": [{"kind": "exact", "value": "GOLANG"},
                                                                     {"kind": "exact", "value": "GO"}]}
    first = box.draft_candidate(**draft)
    assert not first["accepted"] and first["problems"] and first["checks"]["outside_examples"]
    assert box.draft_candidate(**draft)["accepted"]  # the same proposal again = keep it (a human still reviews)
    ok = ToolBox(go, recs, before, snap, kb, ["category"]).draft_candidate(
        action="new_entity", standard_name="GOLANG", rules=[{"kind": "exact", "value": "GOLANG"}])  # the name is a rule too
    assert ok["accepted"] and ok["checks"]["gained_outside_cluster"] == 0


def test_scoped_checks_when_context_differs(tiny_pack_dir):
    kb, recs, snap, before, clusters = _world(tiny_pack_dir)
    go = next(c for c in clusters if "GO" in c.values)
    scoped = ToolBox(go, recs, before, snap, kb, ["category"]).scoped_checks()
    assert set(scoped["GO"]["category"]) == {"language", "errand"}


def test_add_rules_without_an_approved_target_means_same_entity_by_name(tiny_pack_dir):
    kb, recs, snap, before, clusters = _world(tiny_pack_dir)
    js = next(c for c in clusters if c.key == "JAVASCRIPT")
    rules = [{"kind": "alias", "value": v} for v in js.values]
    prior = [{"proposal_id": "P0001", "standard_name": "JavaScript", "action": "new_entity"}]
    for extra in ({"standard_name": "JavaScript"}, {"target_entity_id": "P0001"},  # by name / by this-run id
                  {"target_entity_id": "JavaScript"}):  # the name put in the id field
        box = ToolBox(js, recs, before, snap, kb, ["category"], prior)
        assert box.draft_candidate(action="add_rules", rules=rules, **extra)["accepted"]
        assert box.draft.action == ProposalAction.new_entity and box.draft.standard_name == "JavaScript"
    reg = RegistrySnapshot(version=1, entities=[Entity(entity_id="E1", standard_name="JAVASCRIPT", status=Status.approved,
                                                       rules=[MatchRule(kind="exact", value="JAVASCRIPT")])])
    box = ToolBox(js, recs, matcher.match_all(recs, reg.approved(), kb.cleaning), reg, kb, ["category"])
    assert box.draft_candidate(action="add_rules", standard_name="javascript", rules=[{"kind": "alias", "value": "JAVA SCRIPT"}])["accepted"]
    assert box.draft.action == ProposalAction.add_rules and box.draft.target_entity_id == "E1"


def test_records_of_an_earlier_same_name_proposal_are_not_outside(tiny_pack_dir):
    kb, recs, snap, before, clusters = _world(tiny_pack_dir)
    go = next(c for c in clusters if "GOLANG" in c.values)
    draft = {"action": "new_entity", "standard_name": "GO", "rules": [{"kind": "exact", "value": "GOLANG"}]}
    assert not ToolBox(go, recs, before, snap, kb, ["category"]).draft_candidate(**draft)["accepted"]  # alone: reaches GO
    prior = [{"proposal_id": "P0001", "standard_name": "Go", "rules": ["exact:GO"]}]
    res = ToolBox(go, recs, before, snap, kb, ["category"], prior).draft_candidate(**draft)
    assert res["accepted"] and res["checks"]["outside_same_entity_this_run"] >= 1
    assert res["checks"]["gained_outside_cluster"] == 0
    # two earlier same-name proposals claim the same records: still the same entity, not a conflict
    prior2 = prior + [{"proposal_id": "P0002", "standard_name": "Go", "rules": ["exact:GO"]}]
    res = ToolBox(go, recs, before, snap, kb, ["category"], prior2).draft_candidate(**draft)
    assert res["accepted"] and res["checks"]["gained_outside_cluster"] == 0


def test_batch_keeps_the_answer_as_checked(tiny_pack_dir):
    from entity_agent.llm import StubChatModel

    class _ByName(StubChatModel):  # batch answers "add_rules" with only a standard_name (no target id)
        def _generate(self, messages, stop=None, run_manager=None, **kw):
            import json as _j
            from langchain_core.messages import AIMessage
            from langchain_core.outputs import ChatGeneration, ChatResult
            if "TASK: propose_batch" in str(messages[0].content):
                p = _j.loads(str(messages[1].content))
                ans = [{"cluster_id": c["cluster_id"], "action": "add_rules", "standard_name": "Python",
                        "rules": [{"kind": "alias", "value": v} for v in c["clean_values"]]} for c in p["clusters"]]
                return ChatResult(generations=[ChatGeneration(message=AIMessage(content=_j.dumps({"answers": ans})))])
            return super()._generate(messages, stop, run_manager, **kw)

    kb, recs, snap, before, clusters = _world(tiny_pack_dir)
    js = [c for c in clusters if c.key == "PYTHON"]
    props, log = proposer.propose(js, recs, snap, kb, _ByName(), 10, before=before)
    assert props[0].proposed_by == "proposer-batch"
    assert props[0].action == ProposalAction.new_entity and props[0].standard_name == "Python"
