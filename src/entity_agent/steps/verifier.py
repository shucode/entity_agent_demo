"""Verifier (code; an LLM "is every record really this?" check comes in step 2).

For each proposal, over ALL records (never a sample):
- impact: re-run the matcher with the proposal added and diff against the
  current matches -> gained / lost / switched / gained-outside-the-cluster.
- rule checks: generic-only name, previously rejected, duplicate name, invalid
  regex, short unscoped tokens, undeclared attributes, cluster not covered.
-> recommendation accept / review / reject, with plain-language reasons.

"accept" is only a recommendation; a human still approves it in the packet.
"""
from __future__ import annotations

import re

from ..contracts import (
    CleanRecord,
    Cluster,
    Entity,
    Impact,
    MatchResult,
    Proposal,
    ProposalAction,
    Recommendation,
    RegistrySnapshot,
    RuleKind,
    Status,
    Verdict,
)
from ..knowledge import KnowledgeBase
from .cleaner import clean_value, clean_word
from .matcher import match_all, rule_fires

NEW_ID = "__NEW__"
MAX_LEFT_OUT = 0.3  # an agent-declared 'left out on purpose' is trusted only up to this share of the cluster
SHORT_TOKEN = 3  # unscoped exact/alias values this short are risky (collide with common words)


def apply_proposal(approved: list[Entity], p: Proposal) -> list[Entity]:
    """The approved entities as they would be if `p` were approved."""
    if p.action == ProposalAction.new_entity:
        return [*approved, Entity(entity_id=NEW_ID, standard_name=p.standard_name or "", status=Status.approved, rules=p.rules)]
    if p.action == ProposalAction.add_rules:
        return [e.model_copy(update={"rules": [*e.rules, *p.rules]}) if e.entity_id == p.target_entity_id else e for e in approved]
    return approved


def impact_of(p: Proposal, cluster: Cluster | None, recs: list[CleanRecord], before: list[MatchResult],
              approved: list[Entity], kb: KnowledgeBase) -> Impact:
    target = NEW_ID if p.action == ProposalAction.new_entity else p.target_entity_id
    after = match_all(recs, apply_proposal(approved, p), kb.cleaning)
    cluster_ids = set(cluster.record_ids) if cluster else set()
    imp = Impact()
    for b, a in zip(before, after):
        if b.entity_id == a.entity_id:
            continue
        if b.entity_id is None and a.entity_id == target:
            imp.gained.append(a.record_id)
            if a.record_id not in cluster_ids:
                imp.outside_cluster.append(a.record_id)
        elif b.entity_id is not None and a.entity_id is None:
            imp.lost.append(a.record_id)
        elif b.entity_id is not None and a.entity_id == target:
            imp.switched.append(a.record_id)
    return imp


def verify(
    proposals: list[Proposal],
    clusters: list[Cluster],
    recs: list[CleanRecord],
    before: list[MatchResult],
    snap: RegistrySnapshot,
    kb: KnowledgeBase,
    context_columns: list[str] | None = None,
) -> list[Verdict]:
    cfg = kb.cleaning
    approved = snap.approved()
    clusters_by_id = {c.cluster_id: c for c in clusters}
    generic = {clean_word(g, cfg) for g in kb.generic_terms}
    rejected = {clean_value(e.standard_name, cfg) for e in snap.entities if e.status == Status.not_used}
    approved_names = {clean_value(e.standard_name, cfg): e.entity_id for e in approved}
    verdicts = []

    for p in proposals:
        cluster = clusters_by_id.get(p.cluster_id)
        if p.action in (ProposalAction.unclear, ProposalAction.agent_failed):
            what = "agent could not decide" if p.action == ProposalAction.unclear else "agent failed"
            verdicts.append(Verdict(proposal_id=p.proposal_id, recommendation=Recommendation.review,
                                    reasons=[f"{what}: a human decides (name it via edited_name + edited_rules, "
                                             f"or decision not_entity)"]))
            continue
        if p.action == ProposalAction.not_entity:
            verdicts.append(_verify_not_entity(p, cluster, recs, before, kb, context_columns))
            continue

        rejects, reviews, notes = [], [], []
        name = clean_value(p.standard_name or "", cfg)
        if p.action == ProposalAction.new_entity:
            if name and all(w in generic for w in name.split()):
                rejects.append(f"name '{name}' is only generic words")
            if name in rejected:
                rejects.append(f"name '{name}' was rejected before")
            if name in approved_names:
                rejects.append(f"name '{name}' already exists as {approved_names[name]} (should be add_rules)")
        elif snap.by_id(p.target_entity_id or "") is None or snap.by_id(p.target_entity_id or "").status != Status.approved:
            rejects.append(f"target {p.target_entity_id} is not an approved entity")

        bad_regex = False
        for r in p.rules:
            unknown = [k for k in r.when if context_columns is not None and k not in context_columns]
            if unknown:
                rejects.append(f"rule {r.label()} is scoped on unknown column(s) {unknown}; context columns are {context_columns}")
            if r.kind == RuleKind.pattern:
                try:
                    re.compile(r.value)
                except re.error as e:
                    rejects.append(f"invalid pattern {r.value!r}: {e}")
                    bad_regex = True
            elif not r.when and len(clean_value(r.value, cfg).replace(" ", "")) <= SHORT_TOKEN:
                reviews.append(f"short unscoped token '{r.value}' (may collide with common words; consider a `when`)")
        undeclared = [k for k in p.attributes if k not in kb.attributes]
        if undeclared:
            reviews.append(f"undeclared attributes {undeclared}")
        for k, v in p.attributes.items():
            spec = kb.attributes.get(k)
            if spec and spec.allowed and v not in spec.allowed:
                reviews.append(f"attribute {k}={v!r} not in allowed values")

        imp = Impact()
        if not bad_regex:
            imp = impact_of(p, cluster, recs, before, approved, kb)
            if imp.switched:
                reviews.append(f"takes {len(imp.switched)} record(s) from other entities")
            if imp.lost:
                reviews.append(f"{len(imp.lost)} record(s) become ambiguous/unnamed")
            before_by = {m.record_id: m for m in before}
            was_non = [r for r in imp.gained if before_by[r].method == "non_entity"]
            if was_non:
                reviews.append(f"names {len(was_non)} record(s) a reviewer marked as not an entity")
            if imp.outside_cluster:
                reviews.append(f"also names {len(imp.outside_cluster)} record(s) outside its cluster")
            if cluster:
                uncovered = set(cluster.record_ids) - set(imp.gained)
                if uncovered:
                    if p.leave_out_reason and len(uncovered) <= MAX_LEFT_OUT * len(cluster.record_ids):
                        notes.append(f"{len(uncovered)} cluster record(s) left NA on purpose: {p.leave_out_reason}")
                    else:
                        reviews.append(f"rules miss {len(uncovered)} of {len(cluster.record_ids)} cluster record(s)")
            if not imp.gained and not imp.switched:
                rejects.append("names no records")

        rec = Recommendation.reject if rejects else Recommendation.review if reviews else Recommendation.accept
        verdicts.append(Verdict(proposal_id=p.proposal_id, recommendation=rec, reasons=(rejects + reviews or ["safe: only gains records from its own cluster"]) + notes, impact=imp))
    return verdicts


def _verify_not_entity(p: Proposal, cluster: Cluster | None, recs: list[CleanRecord], before: list[MatchResult],
                       kb: KnowledgeBase, context_columns: list[str] | None) -> Verdict:
    """A not_entity proposal changes no names (entity rules win over it); check what its rules would mark NA for good."""
    rejects, reviews = [], []
    for r in p.rules:
        if context_columns is not None and [k for k in r.when if k not in context_columns]:
            rejects.append(f"rule {r.label()} is scoped on unknown column(s); context columns are {context_columns}")
        if r.kind == RuleKind.pattern:
            try:
                re.compile(r.value)
            except re.error as e:
                rejects.append(f"invalid pattern {r.value!r}: {e}")
    imp = Impact()
    if not rejects:
        in_cluster = set(cluster.record_ids) if cluster else set()
        for rec, m in zip(recs, before):
            if m.entity_id is None and m.method != "empty" and any(rule_fires(r, rec, kb.cleaning) for r in p.rules):
                if rec.record_id not in in_cluster:
                    imp.outside_cluster.append(rec.record_id)
        if imp.outside_cluster:
            reviews.append(f"would also mark {len(imp.outside_cluster)} unmatched record(s) outside its cluster as not an entity")
    rec = Recommendation.reject if rejects else Recommendation.review if reviews else Recommendation.accept
    kind = p.na_kind.value if p.na_kind else "?"
    return Verdict(proposal_id=p.proposal_id, recommendation=rec, impact=imp,
                   reasons=(rejects + reviews or [f"not an entity ({kind}): {p.rationale or 'no reason given'}"]))
