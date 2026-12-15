"""Human review: write a review packet, read the reviewer's decisions back.

The packet is a CSV you open in Excel/Sheets. Each row = one proposal with its
evidence, impact and the Verifier's recommendation. You fill in `decision`, save,
then run `entity-agent apply <run_dir>`. Decisions:

- approve     new_entity / add_rules / not_entity as proposed (edited_name / edited_rules optional)
- reject      say no; a rejected name is remembered, a rejected not_entity just comes back next run
- not_entity  any row: "these values are not entities" -> remembered, never proposed again
              (rules = edited_rules, else the proposal's rules / the cluster's values)

`unclear` and `agent_failed` rows mean the agent could not decide. Answer them with
`not_entity`, or with `approve` + edited_name + edited_rules to create the entity yourself.

`--accept-recommended` fills EMPTY decisions from the recommendation for the
clear cases only (accept -> approve, reject -> reject). `review` rows (including
every unclear / agent_failed row) are never filled automatically.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

from ..contracts import (HUMAN_ACTIONS, CleanRecord, Cluster, Decision, MatchResult, MatchRule, NAKind, Proposal,
                         ProposalAction, Recommendation, RegistrySnapshot, ReviewDecision, Verdict)
from ..knowledge import KnowledgeBase

PACKET_COLUMNS = [
    "proposal_id", "recommendation", "decision", "reviewer", "note", "edited_name", "edited_rules",
    "action", "na_kind", "standard_name", "target_entity_id", "rules", "attributes",
    "n_records", "weight", "values", "reasons", "gained", "switched", "lost", "outside_cluster", "rationale",
]


def write_packet(path: Path, proposals: list[Proposal], verdicts: list[Verdict], clusters: list[Cluster]) -> int:
    """Write the packet; returns how many rows need a decision (all of them: every NA kind is reviewable)."""
    v_by = {v.proposal_id: v for v in verdicts}
    c_by = {c.cluster_id: c for c in clusters}
    order = {Recommendation.review: 0, Recommendation.accept: 1, Recommendation.reject: 2}
    rows = sorted(proposals, key=lambda p: (order[v_by[p.proposal_id].recommendation], -c_by[p.cluster_id].weight))
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8-sig") as f:  # -sig so Excel reads UTF-8
        w = csv.DictWriter(f, fieldnames=PACKET_COLUMNS)
        w.writeheader()
        for p in rows:
            v, c = v_by[p.proposal_id], c_by[p.cluster_id]
            w.writerow({
                "proposal_id": p.proposal_id,
                "recommendation": v.recommendation.value,
                "decision": "", "reviewer": "", "note": "", "edited_name": "", "edited_rules": "",
                "action": p.action.value, "na_kind": p.na_kind.value if p.na_kind else "", "standard_name": p.standard_name or "",
                "target_entity_id": p.target_entity_id or "",
                "rules": "; ".join(r.label() for r in p.rules),
                "attributes": json.dumps(p.attributes, ensure_ascii=False) if p.attributes else "",
                "n_records": len(c.record_ids), "weight": c.weight,
                "values": "; ".join(f"{k} ({n})" for k, n in c.values.items()),
                "reasons": " | ".join(v.reasons),
                "gained": len(v.impact.gained), "switched": len(v.impact.switched),
                "lost": len(v.impact.lost), "outside_cluster": len(v.impact.outside_cluster),
                "rationale": p.rationale,
            })
    return len(rows)


def read_decisions(path: Path, accept_recommended: bool = False, reviewer: str | None = None) -> tuple[list[ReviewDecision], list[str]]:
    """Returns (decisions, ids still pending)."""
    decisions, pending = [], []
    with open(path, newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            raw = (row.get("decision") or "").strip().lower()
            who = (row.get("reviewer") or "").strip() or reviewer
            if not raw and accept_recommended:
                raw = {"accept": "approve", "reject": "reject"}.get(row["recommendation"], "")
                who = f"{reviewer} (accepted recommendation)" if reviewer else None
            if not raw:
                pending.append(row["proposal_id"])
                continue
            if raw not in ("approve", "reject", "not_entity"):
                raise ValueError(f"{row['proposal_id']}: decision must be approve / reject / not_entity, got {raw!r}")
            if not who:
                raise ValueError(f"{row['proposal_id']}: a reviewer name is required (column or --reviewer)")
            edited = (row.get("edited_rules") or "").strip()
            try:
                edited_rules = [MatchRule.parse(x) for x in edited.split(";") if x.strip()] if edited else None
            except ValueError as e:
                raise ValueError(f"{row['proposal_id']}: edited_rules: {e}") from e
            decisions.append(ReviewDecision(
                proposal_id=row["proposal_id"], decision=Decision(raw), reviewer=who,
                note=row.get("note", "") or "", edited_name=(row.get("edited_name") or "").strip() or None, edited_rules=edited_rules,
            ))
    return decisions, pending


def apply_edits(
    proposals: list[Proposal], decisions: list[ReviewDecision], clusters: list[Cluster], recs: list[CleanRecord],
    matches: list[MatchResult], snap: RegistrySnapshot, kb: KnowledgeBase, context_columns: list[str] | None,
) -> tuple[list[Proposal], list[ReviewDecision], list[str], list[str]]:
    """Swap in rules the reviewer edited -- but only after the Verifier re-checks them.

    Returns (proposals, decisions to apply, log lines, ids sent back to pending).
    An edited proposal the Verifier REJECTS is not applied (the reviewer fixes the rules and runs apply again).
    One it only flags for `review` is applied: the reviewer made that call knowingly.
    Also turns a `not_entity` decision (any row) into an approved not_entity proposal, and an approved
    unclear / agent_failed row (with edited_name + edited_rules) into a new_entity proposal -- both re-verified.
    """
    from .verifier import verify

    by_id = {p.proposal_id: p for p in proposals}
    c_by = {c.cluster_id: c for c in clusters}
    log: list[str] = []
    back_to_pending: list[str] = []
    out_decisions, out_props = [], dict(by_id)

    def checked(d: ReviewDecision, changed: Proposal, what: str) -> bool:
        v = verify([changed], clusters, recs, matches, snap, kb, context_columns)[0]
        if v.recommendation == Recommendation.reject:
            log.append(f"{d.proposal_id}: {what} rejected by the Verifier ({'; '.join(v.reasons)}); left pending")
            back_to_pending.append(d.proposal_id)
            return False
        out_props[d.proposal_id] = changed
        out_decisions.append(d.model_copy(update={"decision": Decision.approve}))
        log.append(f"{d.proposal_id}: {what} by {d.reviewer} (Verifier: {v.recommendation.value}; {'; '.join(v.reasons)})")
        return True

    for d in decisions:
        p = by_id.get(d.proposal_id)
        if p is None:
            out_decisions.append(d)
            continue
        base = {**p.model_dump(), "rationale": p.rationale}
        try:
            if d.decision == Decision.not_entity:
                rules = d.edited_rules or (p.rules if p.action == ProposalAction.not_entity else [])
                if not rules:
                    from .proposer import default_non_entity_rules
                    rules = default_non_entity_rules(c_by[p.cluster_id])
                changed = Proposal.model_validate({**base, "action": ProposalAction.not_entity,
                                                   "na_kind": p.na_kind or NAKind.noise, "standard_name": None,
                                                   "target_entity_id": None, "rules": [r.model_dump() for r in rules],
                                                   "rationale": (p.rationale + " [marked not_entity by reviewer]").strip()})
                checked(d, changed, "marked not_entity")
                continue
            if d.decision == Decision.approve and p.action in HUMAN_ACTIONS:
                if not (d.edited_name and d.edited_rules):
                    log.append(f"{d.proposal_id}: {p.action.value} needs edited_name + edited_rules to approve "
                               f"(or decision not_entity); left pending")
                    back_to_pending.append(d.proposal_id)
                    continue
                changed = Proposal.model_validate({**base, "action": ProposalAction.new_entity, "standard_name": d.edited_name,
                                                   "rules": [r.model_dump() for r in d.edited_rules],
                                                   "rationale": (p.rationale + " [entity named by reviewer]").strip()})
                checked(d, changed, f"named '{d.edited_name}' with rules {', '.join(r.label() for r in d.edited_rules)}")
                continue
            if d.edited_rules is None:
                out_decisions.append(d)
                continue
            if d.decision != Decision.approve:
                log.append(f"{d.proposal_id}: edited_rules ignored (decision is {d.decision.value})")
                out_decisions.append(d)
                continue
            changed = Proposal.model_validate({**base, "rules": [r.model_dump() for r in d.edited_rules],
                                               "rationale": (p.rationale + " [rules edited by reviewer]").strip()})
            checked(d, changed, "rules edited -> " + ", ".join(r.label() for r in d.edited_rules))
        except ValueError as e:
            log.append(f"{d.proposal_id}: edit not applied ({e}); left pending")
            back_to_pending.append(d.proposal_id)
    return list(out_props.values()), out_decisions, log, back_to_pending
