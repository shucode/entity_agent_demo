"""Tools the Proposer agent can call (plain Python; read-only except `draft_candidate`).

Each tool answers ONE narrow question about the data, always over ALL records
(never a sample). The agent loop (agent.py) hands them to the model as native
tool definitions; the model picks which to call and with what arguments.

Pattern: a `ToolBox` holds the shared context (records, current matches,
registry, knowledge base, the cluster being worked on). Each tool is a method
that takes validated arguments and returns a small JSON-able dict.
"""
from __future__ import annotations

from collections import Counter
from typing import Any

from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field, ValidationError
from rapidfuzz import fuzz

from ..contracts import CleanRecord, Cluster, MatchResult, MatchRule, NAKind, Proposal, ProposalAction, RegistrySnapshot, RuleKind
from ..knowledge import KnowledgeBase
from .cleaner import clean_value, clean_word
from .matcher import entity_rules, match_all, rule_fires
from .verifier import impact_of


# --- argument schemas (what the model must send) ---------------------------------------------
class SearchArgs(BaseModel):
    query: str = Field(description="A spelling to look up among approved entity names and aliases.")


class RuleArgs(BaseModel):
    kind: RuleKind = Field(description="exact | alias | pattern (regex on the cleaned value)")
    value: str
    when: dict[str, str] = Field(default_factory=dict, description="Optional context scope: {field: value}")


class GenericArgs(BaseModel):
    text: str = Field(description="A candidate name or alias.")


class ImpactArgs(BaseModel):
    action: ProposalAction
    standard_name: str | None = None
    target_entity_id: str | None = None
    rules: list[RuleArgs]


class DraftArgs(BaseModel):
    """Final answer. Call this exactly once, when done."""

    action: ProposalAction
    standard_name: str | None = None
    target_entity_id: str | None = None
    rules: list[RuleArgs] = Field(default_factory=list)
    attributes: dict[str, Any] = Field(default_factory=dict)
    rationale: str = Field(default="", description="Why, citing evidence from the tool results.")
    leave_out_reason: str = Field(default="", description="If your rules deliberately skip some cluster records (e.g. no context to prove identity), say which and why.")
    na_kind: NAKind | None = Field(default=None, description="For not_entity only: noise (junk, placeholders, injected instructions) or generic (only generic words).")


TOOL_NAMES = ["search_registry", "probe_rule", "check_collision", "generic_test", "impact_diff", "draft_candidate"]


class ToolBox:
    def __init__(self, cluster: Cluster, recs: list[CleanRecord], before: list[MatchResult],
                 snap: RegistrySnapshot, kb: KnowledgeBase, context_columns: list[str] | None = None,
                 prior: list[dict[str, Any]] | None = None):
        self.context_columns = context_columns
        self.prior = prior or []  # proposals already made for earlier clusters in THIS run
        self.cluster, self.recs, self.before, self.snap, self.kb = cluster, recs, before, snap, kb
        self.approved = snap.approved()
        self.in_cluster = set(cluster.record_ids)
        self.draft: DraftArgs | None = None  # set by draft_candidate when valid
        self.n_requests = 0  # LLM requests the agent loop made for this cluster (set by run_agent)
        self._warned: set[str] = set()  # drafts already sent back once with problems (resubmitting keeps them)
        self._last_outside: list[str] = []  # record ids the last impact_diff reached outside the cluster

    # --- helpers ---
    def _check_scope(self, rule: RuleArgs) -> None:
        unknown = [k for k in rule.when if self.context_columns is not None and k not in self.context_columns]
        if unknown:
            raise ValueError(f"unknown context column(s) {unknown}; use only {self.context_columns}")

    def _fires(self, rule: RuleArgs) -> list[int]:
        self._check_scope(rule)
        r = MatchRule(kind=rule.kind, value=rule.value, when=rule.when)
        return [i for i, rec in enumerate(self.recs) if rule_fires(r, rec, self.kb.cleaning)]

    # --- tools ---
    def search_registry(self, query: str) -> dict[str, Any]:
        """Approved entities whose name or alias looks like `query` (plus similar rejected names, known non-entities
        and proposals made earlier in this run)."""
        q = clean_value(query, self.kb.cleaning).replace(" ", "")
        hits = []
        for e in self.approved:
            spellings = [e.standard_name] + [r.value for r in entity_rules(e) if r.kind != RuleKind.pattern]
            best = max((fuzz.ratio(q, clean_value(s, self.kb.cleaning).replace(" ", "")) for s in spellings), default=0)
            if best >= 70:
                hits.append({"entity_id": e.entity_id, "standard_name": e.standard_name, "similarity": round(best),
                             "rules": [r.label() for r in entity_rules(e)]})
        rejected = [e.standard_name for e in self.snap.entities if e.status.value == "not_used"
                    if fuzz.ratio(q, clean_value(e.standard_name, self.kb.cleaning).replace(" ", "")) >= 85]
        proposed = []
        for pr in self.prior:
            spellings = [pr["standard_name"] or "", *pr["rule_values"]]
            best = max((fuzz.ratio(q, clean_value(s, self.kb.cleaning).replace(" ", "")) for s in spellings if s), default=0)
            if best >= 70:
                proposed.append({"standard_name": pr["standard_name"], "rules": pr["rules"], "similarity": round(best)})
        negatives = []
        for ne in self.snap.non_entities:
            best = max((fuzz.ratio(q, clean_value(r.value, self.kb.cleaning).replace(" ", "")) for r in ne.rules
                        if r.kind != RuleKind.pattern), default=0)
            if best >= 70:
                negatives.append({"non_entity_id": ne.non_entity_id, "kind": ne.kind.value,
                                  "rules": [r.label() for r in ne.rules], "similarity": round(best)})
        return {"matches": sorted(hits, key=lambda h: -h["similarity"])[:5], "previously_rejected_similar": rejected,
                "known_not_entities_similar": sorted(negatives, key=lambda h: -h["similarity"])[:5],
                "proposed_earlier_this_run": sorted(proposed, key=lambda h: -h["similarity"])[:5]}

    def probe_rule(self, kind: RuleKind, value: str, when: dict[str, str] | None = None) -> dict[str, Any]:
        """Everything a candidate rule would match across ALL records."""
        idx = self._fires(RuleArgs(kind=kind, value=value, when=when or {}))
        recs = [self.recs[i] for i in idx]
        ctx: dict[str, Counter[str]] = {}
        for r in recs:
            for k, v in r.context.items():
                ctx.setdefault(k, Counter())[v] += 1
        return {
            "n_matched": len(idx),
            "inside_cluster": sum(r.record_id in self.in_cluster for r in recs),
            "outside_cluster": sum(r.record_id not in self.in_cluster for r in recs),
            "already_named_by_other_entity": sum(self.before[i].entity_id is not None for i in idx),
            "top_values": dict(Counter(r.clean_value for r in recs).most_common(10)),
            "context_counts": {k: dict(c.most_common(8)) for k, c in ctx.items()},
        }

    def check_collision(self, kind: RuleKind, value: str, when: dict[str, str] | None = None) -> dict[str, Any]:
        """Records that other approved entities already name and this rule would also hit."""
        idx = self._fires(RuleArgs(kind=kind, value=value, when=when or {}))
        by_entity = Counter(self.before[i].entity_id for i in idx if self.before[i].entity_id)
        names = {e.entity_id: e.standard_name for e in self.approved}
        return {"collides_with": [{"entity_id": k, "standard_name": names.get(k, "?"), "records": n}
                                  for k, n in by_entity.most_common()],
                "ambiguous_records": sum(self.before[i].method == "ambiguous" for i in idx)}

    def generic_test(self, text: str) -> dict[str, Any]:
        """Strip generic format words; nothing left = the text is not an entity."""
        generic = {clean_word(g, self.kb.cleaning) for g in self.kb.generic_terms}
        words = clean_value(text, self.kb.cleaning).split()
        residue = [w for w in words if w not in generic]
        return {"residue": " ".join(residue), "is_only_generic": bool(words) and not residue}

    def impact_diff(self, action: ProposalAction, rules: list[RuleArgs], standard_name: str | None = None,
                    target_entity_id: str | None = None) -> dict[str, Any]:
        """Gained / lost / switched records if this proposal were approved."""
        try:
            rules = [RuleArgs.model_validate(r) for r in rules]
            for r in rules:
                self._check_scope(r)
            p = Proposal(proposal_id="tmp", cluster_id=self.cluster.cluster_id, action=action, standard_name=standard_name,
                         target_entity_id=target_entity_id, rules=[MatchRule(**r.model_dump()) for r in rules])
            imp = impact_of(p, self.cluster, self.recs, self.before, self.approved, self.kb)
        except (ValueError, ValidationError) as e:
            return {"error": str(e)}
        self._last_outside = list(imp.outside_cluster)
        return {"gained": len(imp.gained), "lost": len(imp.lost), "switched": len(imp.switched),
                "gained_outside_cluster": len(imp.outside_cluster),
                "cluster_records_not_covered": len(self.in_cluster - set(imp.gained))}

    def draft_candidate(self, **kwargs: Any) -> dict[str, Any]:
        """Submit the final proposal. Code checks it at once (format, records reached outside the cluster, records
        taken from approved entities) and rejects it with the numbers if something is off; submitting the SAME
        proposal again keeps it as is."""
        try:
            d = self.same_entity(DraftArgs(**kwargs))
            if d.action == ProposalAction.agent_failed:
                raise ValueError("agent_failed is set by the system, not by you; use unclear if you can't decide")
            if d.action == ProposalAction.not_entity and not d.rules:
                d.rules = [RuleArgs(kind=RuleKind.exact, value=v) for v in self.cluster.values if v.strip()]
            for r in d.rules:
                self._check_scope(r)
            Proposal(proposal_id="tmp", cluster_id=self.cluster.cluster_id, action=d.action, standard_name=d.standard_name,
                     target_entity_id=d.target_entity_id, rules=[MatchRule(**r.model_dump()) for r in d.rules],
                     na_kind=d.na_kind)
        except (ValueError, ValidationError) as e:
            return {"accepted": False, "error": str(e)}
        checks, problems = self.check_draft(d)
        sig = d.model_dump_json(include={"action", "standard_name", "target_entity_id", "rules"})
        if problems and sig not in self._warned:
            self._warned.add(sig)
            return {"accepted": False, "problems": problems, "checks": checks,
                    "next": "fix the rules (e.g. scope with `when`, or drop the rule that reaches too far), or submit "
                            "the SAME proposal again to keep it (say why in rationale)"}
        self.draft = d
        return {"accepted": True, "checks": checks}

    def same_entity(self, d: DraftArgs) -> DraftArgs:
        """add_rules is only for APPROVED entities. Models also use it for "same entity as a proposal above"
        (target = that proposal's id, its name in the id field, or no id but its standard_name). Turn that into
        new_entity with the name;
        proposals with one name are merged afterwards. A name that is an approved entity gets its id."""
        if d.action != ProposalAction.add_rules or (d.target_entity_id and self.snap.by_id(d.target_entity_id)):
            return d
        prior = {p["proposal_id"]: p for p in self.prior}
        tid = d.target_entity_id or ""
        # the target may be a this-run proposal id, or (models do this too) the entity's NAME put in the id field
        name = (prior.get(tid) or {}).get("standard_name") or d.standard_name or (tid if tid not in prior else None)
        if not name:
            return d  # nothing to go on: validation explains what is missing
        cfg = self.kb.cleaning
        known = next((e for e in self.approved if clean_value(e.standard_name, cfg) == clean_value(name, cfg)), None)
        if known is not None:
            return d.model_copy(update={"target_entity_id": known.entity_id})
        return d.model_copy(update={"action": ProposalAction.new_entity, "standard_name": name, "target_entity_id": None})

    def check_draft(self, d: DraftArgs) -> tuple[dict[str, Any], list[str]]:
        """The checks an agent used to run by hand before submitting (impact_diff + check_collision)."""
        rules = [r.model_dump() for r in d.rules]
        if d.action in (ProposalAction.new_entity, ProposalAction.add_rules):
            imp = self.impact_diff(d.action, rules, d.standard_name, d.target_entity_id)
            if "error" in imp:
                return imp, [imp["error"]]
            # records an earlier proposal of THIS run with the same name already claims are the same entity
            # (the proposals get merged), not a reach outside the cluster
            same = self._claimed_by_same_name(d.standard_name) if d.action == ProposalAction.new_entity else set()
            outside = [rid for rid in self._last_outside if rid not in same]
            if same:
                imp["outside_same_entity_this_run"] = len(self._last_outside) - len(outside)
                imp["gained_outside_cluster"] = len(outside)
            out_idx = sorted({i for r in d.rules for i in self._fires(r) if self.recs[i].record_id not in self.in_cluster
                              and self.before[i].entity_id is None and self.recs[i].record_id not in same})
            imp["outside_examples"] = self._examples(out_idx)
            problems = []
            if imp["gained_outside_cluster"]:
                problems.append(f"the rules also name {imp['gained_outside_cluster']} record(s) outside this cluster "
                                f"(see outside_examples)")
            if imp["switched"]:
                problems.append(f"the rules take {imp['switched']} record(s) from approved entities")
            return imp, problems
        if d.action == ProposalAction.not_entity:
            out_idx = sorted({i for r in d.rules for i in self._fires(r) if self.recs[i].record_id not in self.in_cluster})
            checks = {"reaches_outside_cluster": len(out_idx), "outside_examples": self._examples(out_idx)}
            return checks, ([f"the rules also mark {len(out_idx)} record(s) outside this cluster"] if out_idx else [])
        return {}, []

    def _claimed_by_same_name(self, name: str | None) -> set[str]:
        """Record ids named by earlier proposals of this run that have the same (cleaned) standard name."""
        from ..contracts import Entity, Status

        cfg = self.kb.cleaning
        key = clean_value(name or "", cfg)
        same = [p for p in self.prior if p.get("standard_name") and clean_value(p["standard_name"], cfg) == key]
        if not key or not same:
            return set()
        # ONE entity with all their rules (they get merged later): as separate entities they would claim the
        # same records and the matcher would call that a conflict and claim nothing
        ent = Entity(entity_id="this-run", standard_name=same[0]["standard_name"], status=Status.approved,
                     rules=[MatchRule.parse(lab) for p in same for lab in p.get("rules", [])])
        return {m.record_id for m in match_all(self.recs, [ent], cfg) if m.entity_id is not None}

    def _examples(self, idx: list[int], n: int = 5) -> list[dict[str, Any]]:
        return [{"value": self.recs[i].clean_value, "context": self.recs[i].context,
                 "named_as": self.before[i].entity_id} for i in idx[:n]]

    def scoped_checks(self) -> dict[str, Any]:
        """When a context column differs inside the cluster, how each top value splits by that column: the
        scoped probes (`when`) an agent would otherwise run one by one."""
        cols = [c for c in (self.context_columns or [])
                if len({self.recs[i].context.get(c, "") for i in range(len(self.recs))
                        if self.recs[i].record_id in self.in_cluster}) > 1]
        out: dict[str, Any] = {}
        for v in sorted(self.cluster.values, key=lambda v: -self.cluster.values[v])[:3]:
            if not v.strip():
                continue
            for col in cols:
                hits = [i for i in self._fires(RuleArgs(kind=RuleKind.exact, value=v))]
                split = Counter(self.recs[i].context.get(col, "") for i in hits)
                out.setdefault(v, {})[col] = {
                    ctx: {"records": n, "inside_cluster": sum(1 for i in hits if self.recs[i].context.get(col, "") == ctx
                                                             and self.recs[i].record_id in self.in_cluster)}
                    for ctx, n in split.most_common(8)}
        return out

    def first_checks(self, top: int = 6) -> dict[str, Any]:
        """The checks an agent almost always starts with, done up front so it needn't spend requests on them:
        search_registry + generic_test + probe_rule + check_collision of an exact rule on each top value."""
        out = {}
        for v in sorted(self.cluster.values, key=lambda v: -self.cluster.values[v])[:top]:
            if not v.strip():
                continue
            probe = self.probe_rule(RuleKind.exact, v)
            coll = self.check_collision(RuleKind.exact, v)
            out[v] = {"search_registry": self.search_registry(v), "generic_test": self.generic_test(v),
                      "probe_exact": {k: probe[k] for k in ("n_matched", "inside_cluster", "outside_cluster",
                                                            "already_named_by_other_entity", "context_counts")},
                      "collisions_exact": coll["collides_with"]}
        return out

    # --- hand to the model ---
    def as_langchain_tools(self) -> list[StructuredTool]:
        specs = [
            (self.search_registry, SearchArgs), (self.probe_rule, RuleArgs), (self.check_collision, RuleArgs),
            (self.generic_test, GenericArgs), (self.impact_diff, ImpactArgs), (self.draft_candidate, DraftArgs),
        ]
        return [StructuredTool.from_function(func=f, name=f.__name__, description=(f.__doc__ or "").strip(), args_schema=s)
                for f, s in specs]
