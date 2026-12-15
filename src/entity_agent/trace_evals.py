"""Evals in Phoenix: score a traced run against the pack's labels and attach the scores to its trace.

Pattern ("evals"): a trace shows WHAT the run did; an eval says HOW WELL. Here the evaluator is plain code
(compare with labels, no LLM judge, no extra requests). Two places in Phoenix get the results:

1. Span annotations (Traces tab): every `batch ...` / `agent ...` step gets `proposal_correct`
   (label correct | partly | abstained | wrong, score = share of its records right, explanation = what went
   wrong). The run's root span gets run-level numbers: proposal precision/coverage, LLM requests, tokens,
   and after `apply` the final output precision/coverage. Filter e.g. `annotations['proposal_correct'].label == 'wrong'`.
2. An experiment per run (Datasets tab): the dataset is "the clusters of <pack> at registry vN"; each run
   is one experiment over it, so runs of different proposer versions can be compared cluster by cluster
   (Datasets -> pick the dataset -> select experiments -> Compare).

Only talks to the local Phoenix server (same rule as tracing.py).
"""
from __future__ import annotations

import json
import re
import time
from datetime import datetime
from pathlib import Path
from typing import Any

from .knowledge import Pack, load_labels
from .registry import RegistryStore
from .steps import evaluator, proposer

BASE_URL = "http://127.0.0.1:6006"
PROJECT = "entity-agent"
_CLUSTER_ID = re.compile(r"\bC\d{4}\b")


# -- scoring (no Phoenix needed) ------------------------------------------------
def proposal_registry_version(state: Any, store: RegistryStore) -> int:
    """The registry version the run proposed against (after `apply` the state points at the new one)."""
    if state.phase != "apply":
        return state.registry_version
    for v in store.versions():
        if store.load(v).change_note.startswith(f"run {state.run_id}:"):
            return v - 1
    return state.registry_version


def score_run(state: Any, pack: Pack, store: RegistryStore) -> dict[str, Any] | None:
    """Per pre-merge cluster (the ids the trace steps use): the answer it got and how right it is."""
    labels = load_labels(pack)
    if labels is None or not state.proposals:
        return None
    kb, task = pack.kb, pack.task
    snap = store.load(proposal_registry_version(state, store))
    scores = evaluator.score_proposals(state.proposals, state.clusters, state.clean, state.matches, snap, labels,
                                       kb.cleaning)
    recs_by_id = {r.record_id: r for r in state.clean}
    final_cluster = {c.cluster_id: set(c.record_ids) for c in state.clusters}
    by_proposal_cluster = {s.cluster_id: s for s in scores}
    pre = proposer.cluster_unmatched(state.clean, state.matches, task.cluster_similarity)  # same ids as in the trace
    clusters = {}
    for c in pre:
        home = next((cid for cid, ids in final_cluster.items() if c.record_ids[0] in ids), None)
        s = by_proposal_cluster.get(home)
        if s is None:
            continue  # over the cluster budget: no proposal
        outc = s.subset(set(c.record_ids), with_outside=(home == c.cluster_id))
        label, score = evaluator.verdict(outc)
        clusters[c.cluster_id] = {
            "key": c.key, "values": dict(list(c.values.items())[:10]), "n_records": len(c.record_ids),
            "proposal_id": s.proposal_id, "merged_into": home if home != c.cluster_id else None,
            "action": s.action, "name": s.name, "label": label, "score": score,
            "explanation": evaluator.explain(s, outc, labels, recs_by_id),
            "expected": _expected(c.record_ids, labels),
            "outcomes": outc,
        }
    return {"run_id": state.run_id, "versions": state.versions, "summary": evaluator.proposal_summary(scores, labels),
            "clusters": clusters, "output_eval": state.eval.model_dump(exclude={"errors"}) if state.eval else None}


def _expected(record_ids: list[str], labels: dict[str, str | None]) -> dict[str, int]:
    out: dict[str, int] = {}
    for rid in record_ids:
        if rid in labels:
            k = labels[rid] or "NA"
            out[k] = out.get(k, 0) + 1
    return dict(sorted(out.items(), key=lambda kv: -kv[1]))


def summary_line(ev: dict[str, Any]) -> str:
    s = ev["summary"]
    return (f"proposal eval (vs labels, as if all accepted): precision={s['precision']} coverage={s['coverage']}; "
            f"proposals {s['proposals']}")


# -- Phoenix ----------------------------------------------------------------------
def _client():
    from phoenix.client import Client

    return Client(base_url=BASE_URL)


def _find_trace(client: Any, label: str, tries: int = 10) -> list[dict[str, Any]]:
    """All spans of the run whose root span is named `label` (waits a little for the server to ingest)."""
    for _ in range(tries):
        roots = client.spans.get_spans(project_identifier=PROJECT, name=label, limit=1)
        if roots:
            tid = roots[0]["context"]["trace_id"]
            return client.spans.get_spans(project_identifier=PROJECT, trace_ids=[tid], limit=5000)
        time.sleep(1)
    return []


def _when(s: str) -> datetime:
    return datetime.fromisoformat(s)


def log_to_phoenix(ev: dict[str, Any], label: str, pack_name: str, registry_version: int) -> str:
    """Attach the eval to the run's trace and record the run as an experiment. Returns a one-line report."""
    client = _client()
    spans = _find_trace(client, label)
    if not spans:
        return f"evals: no trace named '{label}' in Phoenix (was the run traced?)"
    root = next(s for s in spans if s["parent_id"] is None)
    steps = [s for s in spans if s["name"].startswith(("batch ", "agent "))]
    route: dict[str, list[str]] = {}
    for s in steps:
        for cid in _CLUSTER_ID.findall(s["name"]):
            route.setdefault(cid, []).append(s["name"].split()[0])

    anns = []
    for s in steps:
        kind = s["name"].split()[0]
        # a batch answer that was not kept was redone by the agent: judge the agent step for it, not the batch
        cids = [c for c in _CLUSTER_ID.findall(s["name"]) if c in ev["clusters"]
                and not (kind == "batch" and "agent" in route.get(c, []))]
        if not cids:
            continue
        outc = {k: v for c in cids for k, v in ev["clusters"][c]["outcomes"].items()}
        lab, score = evaluator.verdict(outc)
        expl = " | ".join(f"{c} {ev['clusters'][c]['label']}: {ev['clusters'][c]['explanation']}" for c in cids)
        anns.append(_ann("proposal_correct", s, lab, score, expl))

    llm = [s for s in spans if s["span_kind"] == "LLM"]
    tokens = sum(int(s["attributes"].get("llm.token_count.total", 0) or 0) for s in llm)
    summ = ev["summary"]
    wrong = [f"{c} {x['explanation']}" for c, x in ev["clusters"].items() if x["label"] == "wrong"]
    anns += [
        _ann("proposal_precision", root, None, summ["precision"],
             f"{summ['correct']} right of {summ['correct'] + summ['wrong_name'] + summ['should_be_na']} named"
             + (" | wrong: " + " | ".join(wrong) if wrong else "")),
        _ann("proposal_coverage", root, None, summ["coverage"],
             f"{summ['correct']} named right; {summ['missed']} missed, {summ['abstained']} left to a human"),
        _ann("llm_requests", root, None, len(llm), f"{len(llm)} requests for {len(ev['clusters'])} cluster(s)"),
        _ann("tokens", root, None, tokens, "prompt + completion, all requests"),
    ]
    if ev.get("output_eval"):
        o = ev["output_eval"]
        anns += [_ann("output_precision", root, None, o["precision"], "final output after human review"),
                 _ann("output_coverage", root, None, o["coverage"], f"missed by reason {o['missed_by_reason']}")]
    client.spans.log_span_annotations(span_annotations=anns, sync=True)

    exp = _log_experiment(client, ev, label, pack_name, registry_version, root, steps, route)
    return f"evals: {len(anns)} annotation(s) on trace {root['context']['trace_id'][:8]}; {exp}"


def _ann(name: str, span: dict[str, Any], label: str | None, score: float | None, explanation: str) -> dict[str, Any]:
    result: dict[str, Any] = {"explanation": explanation[:4000]}
    if label is not None:
        result["label"] = label
    if score is not None:
        result["score"] = score
    return {"name": name, "annotator_kind": "CODE", "span_id": span["context"]["span_id"], "result": result}


def _log_experiment(client: Any, ev: dict[str, Any], label: str, pack_name: str, registry_version: int,
                    root: dict[str, Any], steps: list[dict[str, Any]], route: dict[str, list[str]]) -> str:
    name = f"{pack_name} clusters @ registry v{registry_version}"
    want = {c: {"cluster_key": x["key"], "values": x["values"], "n_records": x["n_records"]}
            for c, x in ev["clusters"].items()}
    try:
        ds = client.datasets.get_dataset(dataset=name)
        have = {e["input"]["cluster_key"] for e in ds.examples}
    except Exception:  # noqa: BLE001 -- not created yet
        ds, have = None, set()
    new = [(c, x) for c, x in want.items() if x["cluster_key"] not in have]
    if ds is None:
        ds = client.datasets.create_dataset(
            name=name, inputs=[x for _, x in new], outputs=[{"expected": ev["clusters"][c]["expected"]} for c, _ in new],
            dataset_description=f"unmatched clusters of {pack_name} at registry v{registry_version}; "
                                "expected = label counts of the cluster's records")
    elif new:
        ds = client.datasets.add_examples_to_dataset(
            dataset=ds, inputs=[x for _, x in new], outputs=[{"expected": ev["clusters"][c]["expected"]} for c, _ in new])
    example_id = {e["input"]["cluster_key"]: e["id"] for e in ds.examples}

    vers = ev.get("versions", {})
    for old in client.experiments.list(dataset_id=ds.id):  # re-scoring a run replaces its experiment
        if old.get("name") == label:
            client.experiments.delete(experiment_id=old["id"])
    exp = client.experiments.create(dataset_id=ds.id, dataset_version_id=ds.version_id, experiment_name=label,
                                    experiment_description=f"proposer {vers.get('proposer')} @ {vers.get('commit')}",
                                    experiment_metadata={**vers, "run_id": ev["run_id"], **{
                                        f"summary_{k}": v for k, v in ev["summary"].items() if k != "proposals"}})
    span_of = {c: s for s in steps for c in _CLUSTER_ID.findall(s["name"])}  # last step that handled the cluster
    tid = root["context"]["trace_id"]
    for c, x in ev["clusters"].items():
        s = span_of.get(c, root)
        run = client.experiments.log_run(
            experiment_id=exp["id"], dataset_example_id=example_id[x["key"]], trace_id=tid,
            output={"action": x["action"], "name": x["name"], "route": " -> ".join(route.get(c, ["code"])),
                    "merged_into": x["merged_into"]},
            start_time=_when(s["start_time"]), end_time=_when(s["end_time"]))
        client.experiments.log_evaluation(experiment_run_id=run["id"], name="proposal_correct", annotator_kind="CODE",
                                          label=x["label"], score=x["score"], explanation=x["explanation"][:4000])
    return f"experiment '{label}' on dataset '{name}' ({len(want)} cluster(s), {len(new)} new)"


def evaluate_run(run_dir: Path, work: str, to_phoenix: bool = True) -> list[str]:
    """Score a saved run (state.json) and, if asked, log it to Phoenix. Also writes proposal_eval.json."""
    from . import tracing
    from .graph import load_state
    from .knowledge import load_pack

    state = load_state(run_dir)
    pack = load_pack(state.pack_root)
    store = RegistryStore(Path(work).resolve() / pack.task.name / "registry")
    ev = score_run(state, pack, store)
    if ev is None:
        return ["evals: no labels or no proposals; skipped"]
    run_dir.joinpath("proposal_eval.json").write_text(json.dumps(ev, indent=1, default=str), encoding="utf-8")
    out = [summary_line(ev)]
    if to_phoenix:
        label = tracing.run_label(state.run_id, pack.task.name, state.llm_kind, state.versions)
        out.append(log_to_phoenix(ev, label, pack.task.name, proposal_registry_version(state, store)))
    return out
