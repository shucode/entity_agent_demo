"""Evaluator (code): score a run's output against the pack's labels.

Names are compared after cleaning (same Cleaner), so case/punctuation don't
count as errors. Basic version for step 1; step 4 adds per-trap scores and
run-to-run drift.
"""
from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from ..contracts import (CleanRecord, Cluster, EvalReport, MatchResult, OutputRow, Proposal, ProposalAction,
                         RegistrySnapshot)
from ..knowledge import CleaningConfig
from .cleaner import clean_value


def evaluate(rows: list[OutputRow], labels: dict[str, str | None], cfg: CleaningConfig) -> EvalReport:
    nc = nw = nac = nam = 0
    has_name = 0  # labeled records whose right answer is a name (coverage denominator)
    errors = []
    missed_by: dict[str, int] = {}
    for r in rows:
        if r.record_id not in labels:
            continue
        want = labels[r.record_id]
        got = r.standard_name
        has_name += want is not None
        if got is not None:
            if want is not None and clean_value(got, cfg) == clean_value(want, cfg):
                nc += 1
            else:
                nw += 1
                errors.append({"record_id": r.record_id, "raw_value": r.raw_value, "got": got, "expected": want or "NA",
                               "type": "wrong_name" if want else "should_be_na", "rule": r.match_rule})
        elif want is None:
            nac += 1
        else:
            nam += 1
            code = (r.na_reason or "unknown").split(":")[0]
            missed_by[code] = missed_by.get(code, 0) + 1
            errors.append({"record_id": r.record_id, "raw_value": r.raw_value, "got": "NA", "expected": want,
                           "type": "missed", "rule": None, "na_reason": r.na_reason})
    return EvalReport(
        run_id=rows[0].run_id if rows else "", registry_version=rows[0].registry_version if rows else 0,
        n_records=len(rows), n_labeled=nc + nw + nac + nam,
        named_correct=nc, named_wrong=nw, na_correct=nac, na_missed=nam,
        precision=round(nc / (nc + nw), 4) if nc + nw else None,
        coverage=round(nc / has_name, 4) if has_name else None,
        missed_by_reason=dict(sorted(missed_by.items(), key=lambda kv: -kv[1])),
        errors=errors,
    )


# ---------------------------------------------------------------------------
# Proposal eval: score the proposer's answers BEFORE a human reviews them.
# "If a reviewer accepted this proposal as-is, which records would end up right?"
# Each proposal is applied on its own to the registry it was proposed against; every record it would name
# (its cluster + anything outside the cluster its rules reach) and every cluster record it leaves NA is
# compared with the label. Used for the Phoenix evals (scores per batch/agent step, per run, per version).
# ---------------------------------------------------------------------------
ABSTAIN = "?"  # unclear / agent_failed: the proposer hands the cluster to a human
_WRONG = ("wrong_name", "should_be_na")


class ProposalScore(BaseModel):
    proposal_id: str
    cluster_id: str
    action: str
    name: str | None = None
    outcomes: dict[str, str] = Field(default_factory=dict)  # record_id -> correct|na_correct|wrong_name|should_be_na|missed|abstained
    got: dict[str, str | None] = Field(default_factory=dict)  # record_id -> name it would get (None = NA, "?" = a human decides)
    outside: list[str] = Field(default_factory=list)  # records outside the cluster the rules reach
    note: str = ""

    def subset(self, record_ids: set[str], with_outside: bool = True) -> dict[str, str]:
        keep = record_ids | (set(self.outside) if with_outside else set())
        return {k: v for k, v in self.outcomes.items() if k in keep}


def outcome(got: str | None, want: str | None, cfg: CleaningConfig) -> str:
    if got == ABSTAIN:
        return "abstained"
    if got is None:
        return "na_correct" if want is None else "missed"
    if want is None:
        return "should_be_na"
    return "correct" if clean_value(got, cfg) == clean_value(want, cfg) else "wrong_name"


def score_proposals(proposals: list[Proposal], clusters: list[Cluster], recs: list[CleanRecord],
                    before: list[MatchResult], snap: RegistrySnapshot, labels: dict[str, str | None],
                    cfg: CleaningConfig) -> list[ProposalScore]:
    """Names are compared like `evaluate` does: the entity's standard name vs the label, after cleaning."""
    from .matcher import match_all
    from .verifier import NEW_ID, apply_proposal

    by_cluster = {c.cluster_id: c for c in clusters}
    approved = snap.approved()
    out = []
    for p in proposals:
        members = set(by_cluster[p.cluster_id].record_ids) if p.cluster_id in by_cluster else set()
        got: dict[str, str | None] = {}
        outside: list[str] = []
        note = ""
        if p.action == ProposalAction.add_rules and not any(e.entity_id == p.target_entity_id for e in approved):
            # e.g. a target proposed earlier in the same run: the registry would skip it, records stay NA
            note = f"target {p.target_entity_id} is not an approved entity: accepting changes nothing"
            got = {rid: None for rid in members}
        elif p.action in (ProposalAction.new_entity, ProposalAction.add_rules):
            ents = apply_proposal(approved, p)
            target = NEW_ID if p.action == ProposalAction.new_entity else p.target_entity_id
            name = next(e.standard_name for e in ents if e.entity_id == target)
            after = match_all(recs, ents, cfg, snap.non_entities)
            for b, a in zip(before, after):
                if a.entity_id == target and (a.record_id in members or b.entity_id != target):
                    got[a.record_id] = name
                    if a.record_id not in members:
                        outside.append(a.record_id)
            for rid in members:
                got.setdefault(rid, None)
        else:
            fill = None if p.action == ProposalAction.not_entity else ABSTAIN
            got = {rid: fill for rid in members}
        out.append(ProposalScore(
            proposal_id=p.proposal_id, cluster_id=p.cluster_id, action=p.action.value,
            name=p.standard_name or (next((e.standard_name for e in approved if e.entity_id == p.target_entity_id), p.target_entity_id)),
            outcomes={rid: outcome(g, labels[rid], cfg) for rid, g in got.items() if rid in labels},
            got={rid: g for rid, g in got.items() if rid in labels}, outside=outside, note=note))
    return out


def verdict(outcomes: dict[str, str]) -> tuple[str, float | None]:
    """(label, score) for a set of record outcomes: wrong > abstained > partly > correct; score = share right."""
    if not outcomes:
        return "unlabeled", None
    vals = list(outcomes.values())
    right = sum(v in ("correct", "na_correct") for v in vals)
    if any(v in _WRONG for v in vals):
        label = "wrong"
    elif "abstained" in vals:
        label = "abstained"
    elif right < len(vals):
        label = "partly"
    else:
        label = "correct"
    return label, round(right / len(vals), 4)


def explain(s: ProposalScore, outcomes: dict[str, str], labels: dict[str, str | None],
            recs_by_id: dict[str, CleanRecord], n: int = 4) -> str:
    """One readable line: what was proposed, how many records right, examples of what went wrong."""
    what = f"{s.action}" + (f" '{s.name}'" if s.name else "")
    right = sum(v in ("correct", "na_correct") for v in outcomes.values())
    parts = [f"{what}: {right}/{len(outcomes)} records right"] + ([s.note] if s.note else [])
    if s.outside:
        parts.append(f"rules reach {len(s.outside)} record(s) outside the cluster")
    bad = [(rid, v) for rid, v in outcomes.items() if v not in ("correct", "na_correct")]
    for rid, v in bad[:n]:
        g = s.got.get(rid)
        parts.append(f"{v}: '{recs_by_id[rid].clean_value}' -> {g if g is not None else 'NA'} "
                     f"(expected {labels.get(rid) or 'NA'})")
    if len(bad) > n:
        parts.append(f"+{len(bad) - n} more")
    return "; ".join(parts)


def proposal_summary(scores: list[ProposalScore], labels: dict[str, str | None]) -> dict[str, Any]:
    """Run-level: precision/coverage of the proposals as if all were accepted as-is
    (coverage = right names / judged records whose label has a name)."""
    allo: dict[str, str] = {}
    for s in scores:
        allo.update(s.outcomes)
    c = {k: sum(v == k for v in allo.values())
         for k in ("correct", "na_correct", "wrong_name", "should_be_na", "missed", "abstained")}
    named = c["correct"] + c["wrong_name"] + c["should_be_na"]
    has_name = sum(labels.get(rid) is not None for rid in allo)
    return {**c, "records": len(allo),
            "precision": round(c["correct"] / named, 4) if named else None,
            "coverage": round(c["correct"] / has_name, 4) if has_name else None,
            "proposals": {lab: sum(verdict(s.outcomes)[0] == lab for s in scores)
                          for lab in ("correct", "partly", "abstained", "wrong", "unlabeled")}}
