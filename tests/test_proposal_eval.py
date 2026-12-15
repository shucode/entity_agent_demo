"""Proposal evals: score the proposer's answers against the labels before a human reviews them."""
import json

from entity_agent.cli import main
from entity_agent.contracts import MatchRule, NAKind, Proposal, ProposalAction, RuleKind
from entity_agent.knowledge import load_labels, load_pack
from entity_agent.steps import evaluator
from test_agent import _world

A = ProposalAction


def _score(pack_dir, p):
    kb, recs, snap, before, clusters = _world(pack_dir)
    labels = load_labels(load_pack(pack_dir))
    c = next(c for c in clusters if c.cluster_id == p.cluster_id)
    [s] = evaluator.score_proposals([p], clusters, recs, before, snap, labels, kb.cleaning)
    return s, c, evaluator.verdict(s.outcomes)


def _cluster_of(pack_dir, key):
    return next(c.cluster_id for c in _world(pack_dir)[4] if c.key == key)


def test_unscoped_go_is_wrong_scoped_go_is_correct(tiny_pack_dir):
    go = _cluster_of(tiny_pack_dir, "GO")  # records 8 (language) and 10 (errand, label NA)
    s, _, (label, score) = _score(tiny_pack_dir, Proposal(proposal_id="P1", cluster_id=go, action=A.new_entity,
                                                          standard_name="GO", rules=[MatchRule(kind=RuleKind.exact, value="GO")]))
    assert label == "wrong" and s.outcomes == {"8": "correct", "10": "should_be_na"} and score == 0.5
    # the standard name is itself an (unscoped) rule, so name the entity GOLANG to see the scope work
    rule = MatchRule(kind=RuleKind.alias, value="GO", when={"category": "language"})
    s2, _, (label, _) = _score(tiny_pack_dir, Proposal(proposal_id="P1", cluster_id=go, action=A.new_entity,
                                                       standard_name="GOLANG", rules=[rule]))
    assert s2.outcomes == {"8": "wrong_name", "9": "wrong_name", "10": "na_correct"} and label == "wrong"
    assert s2.outside == ["9"]  # the name GOLANG is a rule too: it reaches the Golang record


def test_rules_reaching_outside_the_cluster_are_judged_too(tiny_pack_dir):
    java = _cluster_of(tiny_pack_dir, "JAVA")
    p = Proposal(proposal_id="P1", cluster_id=java, action=A.new_entity, standard_name="JAVA",
                 rules=[MatchRule(kind=RuleKind.pattern, value="^JAVA")])
    s, _, (label, _) = _score(tiny_pack_dir, p)
    assert set(s.outside) == {"5", "6"}  # JAVASCRIPT / JAVA SCRIPT
    assert s.outcomes["5"] == "wrong_name" and label == "wrong"
    assert "outside the cluster" in evaluator.explain(s, s.outcomes, load_labels(load_pack(tiny_pack_dir)),
                                                      {r.record_id: r for r in _world(tiny_pack_dir)[1]})


def test_not_entity_misses_and_unclear_abstains(tiny_pack_dir):
    py = _cluster_of(tiny_pack_dir, "PYTHON")
    s, c, (label, score) = _score(tiny_pack_dir, Proposal(proposal_id="P1", cluster_id=py, action=A.not_entity,
                                                          na_kind=NAKind.noise, rules=[MatchRule(kind=RuleKind.exact, value="PYTHON")]))
    assert label == "partly" and score == 0.0 and set(s.outcomes.values()) == {"missed"}
    _, _, (label, _) = _score(tiny_pack_dir, Proposal(proposal_id="P1", cluster_id=py, action=A.unclear))
    assert label == "abstained"


def test_run_prints_proposal_eval_and_evals_command_writes_it(tiny_pack_dir, tmp_path, capsys):
    work = tmp_path / "work"
    assert main(["--work", str(work), "run", str(tiny_pack_dir)]) == 0
    assert "proposal eval (vs labels" in capsys.readouterr().out
    run = sorted((work / "tiny" / "runs").iterdir())[-1]
    (run / "proposal_eval.json").unlink()
    assert main(["--work", str(work), "evals", str(run), "--no-phoenix"]) == 0
    ev = json.loads((run / "proposal_eval.json").read_text(encoding="utf-8"))
    assert ev["clusters"] and {"precision", "coverage", "proposals"} <= set(ev["summary"])
    assert all(x["label"] in ("correct", "partly", "abstained", "wrong") for x in ev["clusters"].values())


def test_trace_metadata_names_the_values_by_the_packs_column(tiny_pack_dir):
    from entity_agent.steps import proposer

    kb, recs, snap, before, clusters = _world(tiny_pack_dir)
    py = next(c for c in clusters if c.key == "PYTHON")
    meta = proposer.trace_metadata([py], {r.record_id: r for r in recs}, "tool_name", "agent", ["short value"])
    raw = {r.record_id: r.raw_value for r in recs}
    assert meta["tool_name"].split(" | ") == list(dict.fromkeys(raw[i] for i in py.record_ids))
    assert meta["tool_name"].startswith("Python | ") and meta["cluster_ids"] == py.cluster_id
    assert meta["route"] == "agent" and meta["why"] == "short value"


def test_add_rules_to_an_unapproved_target_changes_nothing(tiny_pack_dir):
    py = _cluster_of(tiny_pack_dir, "PYTHON")
    s, _, (label, _) = _score(tiny_pack_dir, Proposal(proposal_id="P2", cluster_id=py, action=A.add_rules,
                                                      target_entity_id="P0001",
                                                      rules=[MatchRule(kind=RuleKind.alias, value="PYTHON")]))
    assert set(s.outcomes.values()) == {"missed"} and label == "partly" and "P0001" in s.note
