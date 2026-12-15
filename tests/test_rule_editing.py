"""Reviewer edits a proposal's rules in the packet; the Verifier re-checks them before they are applied."""
import csv

from entity_agent.cli import main
from entity_agent.contracts import MatchRule, RuleKind
from entity_agent.graph import load_state
from entity_agent.registry import RegistryStore


def test_rule_label_parse_round_trip():
    r = MatchRule(kind=RuleKind.alias, value="GO", when={"category": "language", "partner": "x y"})
    assert MatchRule.parse(r.label()) == r
    assert MatchRule.parse("pattern:^JAVA\\s?SCRIPT") == MatchRule(kind=RuleKind.pattern, value="^JAVA\\s?SCRIPT")


def _run_and_edit(tiny_pack_dir, tmp_path, edited_rules):
    work = tmp_path / "work"
    assert main(["--work", str(work), "run", str(tiny_pack_dir)]) == 0
    run = sorted((work / "tiny" / "runs").iterdir())[-1]
    path = run / "review_packet.csv"
    rows = list(csv.DictReader(open(path, encoding="utf-8-sig")))
    for r in rows:
        if r["standard_name"] == "GO":
            r["decision"], r["edited_rules"] = "approve", edited_rules
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    assert main(["--work", str(work), "apply", str(run), "--reviewer", "test-reviewer", "--accept-recommended"]) == 0
    return work, run


def test_scoped_rule_fixes_the_go_case(tiny_pack_dir, tmp_path):
    work, run = _run_and_edit(tiny_pack_dir, tmp_path, "exact:GO[category=language]")
    snap = RegistryStore(work / "tiny" / "registry").load()
    go = next(e for e in snap.approved() if e.standard_name == "GO")
    assert [r.label() for r in go.rules] == ["exact:GO[category=language]"]
    out = {r["record_id"]: r for r in csv.DictReader(open(run / "output.csv", encoding="utf-8-sig"))}
    assert out["8"]["standard_value"] == "GO"      # "Go", category=language
    assert out["10"]["standard_value"] == ""       # "go", category=errand stays NA


def test_bad_edit_is_not_applied_and_stays_pending(tiny_pack_dir, tmp_path):
    work, run = _run_and_edit(tiny_pack_dir, tmp_path, "exact:GO[categroy=language]")  # typo'd column
    snap = RegistryStore(work / "tiny" / "registry").load()
    assert "GO" not in {e.standard_name for e in snap.approved()}
    state = load_state(run)
    assert any("rejected by the Verifier" in line for line in state.log)
    assert len(state.pending) >= 1
