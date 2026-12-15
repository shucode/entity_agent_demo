"""Second domain on the SAME engine: job titles. Passing this with no engine changes is the generality check."""
import csv
import importlib.util
import json
from pathlib import Path

from entity_agent.cli import main

PACK = Path(__file__).resolve().parents[1] / "packs" / "job_titles"


def test_generator_is_deterministic():
    spec = importlib.util.spec_from_file_location("gen_jobs", PACK / "generate.py")
    gen = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gen)
    before = {f: (PACK / f).read_bytes() for f in ("data/input.csv", "labels.csv")}
    gen.main()
    assert before == {f: (PACK / f).read_bytes() for f in before}


def test_traps_are_planted():
    rows = list(csv.DictReader(open(PACK / "data" / "input.csv", encoding="utf-8")))
    labels = {r["id"]: r["expected_standard_name"] for r in csv.DictReader(open(PACK / "labels.csv", encoding="utf-8"))}
    partner = {(r["department"], labels[r["id"]]) for r in rows if r["job_title"] == "Partner"}
    assert {("Legal", "LAW PARTNER"), ("Channel", "PARTNER MANAGER"), ("Engineering", "")} <= partner
    assert all(labels[r["id"]] == "" for r in rows if r["job_title"] == "Manager")  # generic alone -> NA
    assert {labels[r["id"]] for r in rows if r["job_title"] == "PM"} == {"PRODUCT MANAGER", ""}


def test_runs_end_to_end_with_stub(tmp_path):
    work = tmp_path / "w"
    assert main(["--work", str(work), "run", str(PACK)]) == 0
    run = sorted((work / "job_titles" / "runs").iterdir())[-1]
    assert main(["--work", str(work), "apply", str(run), "--reviewer", "test-reviewer", "--accept-recommended"]) == 0
    ev = json.load(open(run / "eval.json"))
    assert ev["n_labeled"] == 233 and 0 < ev["precision"] < 1
