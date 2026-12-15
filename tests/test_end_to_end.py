"""End to end on the tiny pack with the offline stub, in a temp work folder.

The reviewer here is a test fixture ("test-reviewer") -- it exercises the
apply path; real packets are decided by a person.
"""
import csv

from entity_agent.cli import main
from entity_agent.graph import load_state
from entity_agent.knowledge import load_pack
from entity_agent.registry import RegistryStore


def _only_run_dir(work):
    runs = sorted((work / "tiny" / "runs").iterdir())
    return runs[-1]


def test_cold_start_then_second_run(tiny_pack_dir, tmp_path, monkeypatch):
    work = tmp_path / "work"
    # 1) cold start: empty registry -> everything goes to the Proposer
    assert main(["--work", str(work), "run", str(tiny_pack_dir)]) == 0
    run1 = _only_run_dir(work)
    s1 = load_state(run1)
    assert s1.status == "awaiting_review" and s1.registry_version == 0
    packet = list(csv.DictReader(open(run1 / "review_packet.csv", encoding="utf-8-sig")))
    recs = {r["standard_name"]: r["recommendation"] for r in packet}
    assert recs["PYTHON"] == "accept"
    assert recs["GO"] == "review"  # short unscoped token that also catches the non-language "go" row

    # 2) apply: clear recommendations only; 'review' rows stay pending
    assert main(["--work", str(work), "apply", str(run1), "--reviewer", "test-reviewer", "--accept-recommended"]) == 0
    s1 = load_state(run1)
    assert s1.status == "done" and s1.registry_version == 1
    assert set(s1.pending) == {r["proposal_id"] for r in packet if r["recommendation"] == "review"}
    snap = RegistryStore(work / "tiny" / "registry").load()
    assert {e.standard_name for e in snap.approved()} == {"PYTHON", "JAVASCRIPT", "JAVA", "GOLANG"}
    assert all(e.approved_by == "test-reviewer (accepted recommendation)" for e in snap.approved())
    out = {r["record_id"]: r for r in csv.DictReader(open(run1 / "output.csv", encoding="utf-8-sig"))}
    assert out["2"]["standard_value"] == "PYTHON" and out["2"]["match_rule"] == "exact:PYTHON"
    assert out["4"]["match_rule"] == "alias:PYHTON"
    assert out["10"]["standard_value"] == ""  # NA
    assert (run1 / "output.sql").read_text(encoding="utf-8").startswith("CREATE OR REPLACE TABLE tiny_standardized")
    ev = s1.eval
    assert ev.precision < 1.0  # stub named GOLANG instead of GO: a known stub weakness the eval must catch
    assert any(e["got"] == "GOLANG" and e["expected"] == "GO" for e in ev.errors)

    # 3) second run: the Matcher now names most records; only the tail is proposed
    assert main(["--work", str(work), "run", str(tiny_pack_dir)]) == 0
    run2 = _only_run_dir(work)
    s2 = load_state(run2)
    assert s2.registry_version == 1
    assert sum(m.method == "rule" for m in s2.matches) == 8
    assert {c.key for c in s2.clusters} == {"C++", "GO"}  # empty values are settled NA, never proposed
    assert all(m.method == "empty" for r, m in zip(s2.clean, s2.matches) if not r.clean_value.strip())


def test_rejected_name_is_remembered(tiny_pack_dir, tmp_path):
    work = tmp_path / "work"
    main(["--work", str(work), "run", str(tiny_pack_dir)])
    run1 = _only_run_dir(work)
    rows = list(csv.DictReader(open(run1 / "review_packet.csv", encoding="utf-8-sig")))
    for r in rows:
        if r["standard_name"] == "GOLANG":
            r["decision"], r["reviewer"], r["note"] = "reject", "test-reviewer", "alias of GO, not its own entity"
    with open(run1 / "review_packet.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    main(["--work", str(work), "apply", str(run1)])
    snap = RegistryStore(work / "tiny" / "registry").load()
    golang = [e for e in snap.entities if e.standard_name == "GOLANG"][0]
    assert golang.status.value == "not_used" and golang.approved_by == "test-reviewer"

    # next run: GOLANG is not re-proposed as a new entity
    main(["--work", str(work), "run", str(tiny_pack_dir)])
    s2 = load_state(_only_run_dir(work))
    golang_props = [p for p in s2.proposals if p.standard_name == "GOLANG"]
    assert golang_props == []


def test_apply_refuses_stale_registry(tiny_pack_dir, tmp_path):
    work = tmp_path / "work"
    main(["--work", str(work), "run", str(tiny_pack_dir)])
    first = _only_run_dir(work)
    import time; time.sleep(1.1)  # run ids are per-second
    main(["--work", str(work), "run", str(tiny_pack_dir)])
    second = _only_run_dir(work)
    assert main(["--work", str(work), "apply", str(first), "--reviewer", "test-reviewer", "--accept-recommended"]) == 0
    assert main(["--work", str(work), "apply", str(second), "--reviewer", "test-reviewer", "--accept-recommended"]) == 1
