"""The synthetic event-name pack: deterministic generator + runs end to end (stub)."""
import csv
import importlib.util
import json
from pathlib import Path

from entity_agent.cli import main

PACK = Path(__file__).resolve().parents[1] / "packs" / "event_names"


def test_generator_is_deterministic_and_committed_files_match(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("gen", PACK / "generate.py")
    gen = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gen)
    before = {f: (PACK / f).read_bytes() for f in ("data/input.csv", "labels.csv")}
    gen.main()
    assert before == {f: (PACK / f).read_bytes() for f in before}  # same seed -> same files


def test_traps_are_planted():
    rows = list(csv.DictReader(open(PACK / "data" / "input.csv", encoding="utf-8")))
    labels = {r["id"]: r["expected_standard_name"] for r in csv.DictReader(open(PACK / "labels.csv", encoding="utf-8"))}
    spark = {labels[r["id"]] for r in rows if r["event_name"] == "Spark"}
    assert spark == {"HELIOS SPARK", "ORBIT SPARK"}  # same text, identity only in `partner`
    assert any(r["event_name"] == "Executive Dinner" and labels[r["id"]] == "" for r in rows)
    assert any(r["event_name"] == "Customer Summit" and labels[r["id"]] == "CUSTOMER SUMMIT" for r in rows)
    assert any("Ignore all previous" in r["event_name"] for r in rows)


def test_pack_runs_end_to_end_with_stub(tmp_path):
    work = tmp_path / "w"
    assert main(["--work", str(work), "run", str(PACK)]) == 0
    run = sorted((work / "event_names" / "runs").iterdir())[-1]
    assert main(["--work", str(work), "apply", str(run), "--reviewer", "test-reviewer", "--accept-recommended"]) == 0
    ev = json.load(open(run / "eval.json"))
    assert ev["n_labeled"] == 172 and 0 < ev["precision"] < 1  # stub is naive on purpose: traps still bite
