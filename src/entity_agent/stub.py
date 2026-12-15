"""Offline stub answers: simple, deterministic, generic (no domain words).

They stand in for the real LLM so the whole loop runs without a network. They
are deliberately naive -- the point is that the loop, contracts and review
flow work. Quality comes from the real LLM and, in step 2, from the
Proposer agent's tools. Evals will show the gap between the stub and a live LLM.
"""
from __future__ import annotations

from typing import Any

from rapidfuzz import fuzz


def _propose_entity(p: dict[str, Any]) -> dict[str, Any]:
    cluster = p["cluster"]
    values: dict[str, int] = cluster["clean_values"]
    head = max(values, key=lambda v: (values[v], -len(v), v)) if values else ""
    generic = {g.upper() for g in p.get("generic_terms", [])}
    rejected = {n.upper() for n in p["registry"].get("rejected_names", [])}

    if not head.strip():
        return {"action": "not_entity", "na_kind": "noise", "rationale": "stub: empty value"}
    if all(w in generic for w in head.split()):
        return {"action": "not_entity", "na_kind": "generic", "rationale": "stub: only generic words"}
    if head in rejected:
        return {"action": "unclear", "rationale": "stub: name was rejected before"}

    # close to an approved entity's name or alias -> add aliases to it
    for e in p["registry"]["approved"]:
        spellings = [e["standard_name"].upper()] + [r["value"].upper() for r in e["rules"] if r["kind"] != "pattern" and not r["when"]]
        if any(fuzz.ratio(head.replace(" ", ""), s.replace(" ", "")) >= 88 for s in spellings):
            return {"action": "add_rules", "target_entity_id": e["entity_id"],
                    "rules": [{"kind": "alias", "value": v} for v in values],
                    "rationale": f"stub: close spelling of {e['standard_name']}"}

    return {"action": "new_entity", "standard_name": head,
            "rules": [{"kind": "alias", "value": v} for v in values if v != head] or [{"kind": "exact", "value": head}],
            "rationale": f"stub: most common value in a cluster of {cluster['n_records']}"}


def _judge_borderline(p: dict[str, Any]) -> dict[str, Any]:
    same = p["similarity"] >= 92
    return {"same_entity": same, "reason": f"stub: similarity {p['similarity']} {'>=' if same else '<'} 92"}


def _propose_batch(p: dict[str, Any]) -> dict[str, Any]:
    shared = {k: v for k, v in p.items() if k != "clusters"}
    return {"answers": [{"cluster_id": c["cluster_id"], **_propose_entity({**shared, "cluster": c})} for c in p["clusters"]]}


STUB_HANDLERS = {
    "propose_entity": _propose_entity,
    "propose_batch": _propose_batch,
    "judge_borderline": _judge_borderline,
}
