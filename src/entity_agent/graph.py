"""The workflow as a LangGraph graph.

LangGraph in three ideas:
1. **State** -- one typed object (`RunState`) that flows through the graph.
2. **Nodes** -- plain functions `state -> dict of updated fields`. LangGraph
   merges the dict into the state. (Fields with a *reducer*, like `log`, are
   appended to instead of replaced.)
3. **Edges** -- which node runs next. A *conditional* edge is a function that
   looks at the state and returns the next node's name.

Human review = a pause. The graph runs in two phases over the SAME graph:

    phase "propose":  clean -> match -> propose -> verify -> packet --(pending?)--> END (wait for human)
                                     \\--(nothing unmatched)--> write -> evaluate
    phase "apply":    update -> write -> evaluate          (after the packet is filled in)

Between the phases the state is saved to `state.json` in the run folder. (A
LangGraph *checkpointer* + `interrupt()` does the same thing built in; we can
switch to it later -- the explicit file is easier to see and debug first.)
"""
from __future__ import annotations

import operator
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated

from langchain_core.language_models.chat_models import BaseChatModel
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

from .contracts import (
    CleanRecord,
    Cluster,
    EvalReport,
    MatchResult,
    OutputRow,
    Proposal,
    Record,
    ReviewDecision,
    Verdict,
)
from .knowledge import Pack, load_labels
from .registry import RegistryStore, apply_decisions
from .steps import cleaner, evaluator, matcher, proposer, review, verifier, writer


class RunState(BaseModel):
    run_id: str
    pack_root: str
    llm_kind: str = "stub"
    phase: str = "propose"  # propose | apply
    status: str = "started"  # started | awaiting_review | done
    registry_version: int = 0
    versions: dict[str, str] = Field(default_factory=dict)  # engine / proposer / commit that produced this run
    records: list[Record] = Field(default_factory=list)
    clean: list[CleanRecord] = Field(default_factory=list)
    matches: list[MatchResult] = Field(default_factory=list)
    clusters: list[Cluster] = Field(default_factory=list)
    proposals: list[Proposal] = Field(default_factory=list)
    verdicts: list[Verdict] = Field(default_factory=list)
    decisions: list[ReviewDecision] = Field(default_factory=list)
    pending: list[str] = Field(default_factory=list)  # proposal ids still waiting for a human
    output: list[OutputRow] = Field(default_factory=list)
    eval: EvalReport | None = None
    log: Annotated[list[str], operator.add] = Field(default_factory=list)  # reducer: nodes append


@dataclass
class RunContext:
    """Things nodes need that are not data: the pack, the registry store, the LLM, where to write."""

    pack: Pack
    store: RegistryStore
    run_dir: Path
    llm: BaseChatModel | None = None


def build_graph(ctx: RunContext):
    kb, task = ctx.pack.kb, ctx.pack.task

    # -- nodes ---------------------------------------------------------------
    def clean(s: RunState) -> dict:
        out = cleaner.clean_records(s.records, kb.cleaning)
        return {"clean": out, "log": [f"clean: {len(out)} records"]}

    def match(s: RunState) -> dict:
        snap = ctx.store.load()
        res = matcher.match_all(s.clean, snap.approved(), kb.cleaning, snap.non_entities)
        n_rule = sum(m.method == "rule" for m in res)
        if ctx.llm is not None and task.borderline_threshold is not None:
            res = matcher.borderline(s.clean, res, snap.approved(), kb.cleaning, ctx.llm, task.borderline_threshold)
        n_llm = sum(m.method == "llm_borderline" for m in res)
        n_amb = sum(m.method == "ambiguous" for m in res)
        n_settled = sum(m.method in matcher.SETTLED_NA for m in res)
        return {"matches": res, "registry_version": snap.version,
                "log": [f"match (registry v{snap.version}): {n_rule} by rule, {n_llm} by LLM borderline, "
                        f"{n_amb} ambiguous, {n_settled} empty/known non-entity, "
                        f"{len(res) - n_rule - n_llm - n_amb - n_settled} unmatched"]}

    def propose(s: RunState) -> dict:
        if ctx.llm is None:
            raise RuntimeError("propose needs an LLM (use the stub for offline runs)")
        snap = ctx.store.load()
        clusters = proposer.cluster_unmatched(s.clean, s.matches, task.cluster_similarity)
        props, log = proposer.propose(clusters, s.clean, snap, kb, ctx.llm, task.max_clusters_per_run, before=s.matches,
                                         context_columns=task.context_columns, batch_size=task.batch_size,
                                         value_column=task.value_column)
        n_before = len(props)
        props, clusters, merge_log = proposer.merge_same_entity(props, clusters, kb.cleaning)
        return {"clusters": clusters, "proposals": props,
                "log": [f"propose: {len(clusters) + len(merge_log)} clusters -> {n_before} proposals -> {len(props)} after merging same-entity", *log, *merge_log]}

    def verify(s: RunState) -> dict:
        v = verifier.verify(s.proposals, s.clusters, s.clean, s.matches, ctx.store.load(), kb, task.context_columns)
        counts = {r: sum(x.recommendation.value == r for x in v) for r in ("accept", "review", "reject")}
        return {"verdicts": v, "log": [f"verify: {counts}"]}

    def packet(s: RunState) -> dict:
        n = review.write_packet(ctx.run_dir / "review_packet.csv", s.proposals, s.verdicts, s.clusters)
        pending = [p.proposal_id for p in s.proposals]
        return {"pending": pending, "status": "awaiting_review" if n else s.status,
                "log": [f"packet: {n} proposal(s) need a decision -> {ctx.run_dir / 'review_packet.csv'}"]}

    def update(s: RunState) -> dict:
        if not s.decisions:
            return {"log": ["update: no decisions; registry unchanged"]}
        current = ctx.store.load()
        props, decisions, edit_log, back = review.apply_edits(s.proposals, s.decisions, s.clusters, s.clean, s.matches,
                                                              current, kb, task.context_columns)
        if not decisions:
            return {"pending": [*s.pending, *back], "log": ["update: no decisions applied; registry unchanged", *edit_log]}
        snap, log = apply_decisions(current, props, decisions)
        snap.change_note = f"run {s.run_id}: {len(decisions)} decision(s)"
        saved = ctx.store.save(snap)
        return {"registry_version": saved.version, "pending": [*s.pending, *back],
                "log": [f"update: registry -> v{saved.version}", *edit_log, *log]}

    def write(s: RunState) -> dict:
        snap = ctx.store.load()
        res = matcher.match_all(s.clean, snap.approved(), kb.cleaning, snap.non_entities)  # deterministic: approved rules only
        # keep borderline LLM matches from this run if the rules still leave the record unmatched
        approved_ids = {e.entity_id for e in snap.approved()}
        old = {m.record_id: m for m in s.matches if m.method == "llm_borderline" and m.entity_id in approved_ids}
        res = [old.get(m.record_id, m) if m.entity_id is None else m for m in res]
        reasons = writer.na_reasons(res, s.clusters, s.proposals, s.decisions, s.pending)
        rows = writer.build_rows(s.clean, res, snap, kb.output_template, s.run_id, reasons)
        writer.write_outputs(ctx.run_dir, rows, snap, task.output_table)
        named = sum(r.entity_id is not None for r in rows)
        na = {}
        for r in rows:
            if r.entity_id is None:
                code = (r.na_reason or "unknown").split(":")[0]
                na[code] = na.get(code, 0) + 1
        return {"output": rows, "registry_version": snap.version, "status": "done",
                "log": [f"write: {named}/{len(rows)} named (registry v{snap.version}) -> {ctx.run_dir / 'output.csv'}",
                        f"write: NA by reason {dict(sorted(na.items(), key=lambda kv: -kv[1]))}"]}

    def evaluate(s: RunState) -> dict:
        labels = load_labels(ctx.pack)
        if labels is None:
            return {"log": ["evaluate: pack has no labels; skipped"]}
        rep = evaluator.evaluate(s.output, labels, kb.cleaning)
        ctx.run_dir.joinpath("eval.json").write_text(rep.model_dump_json(indent=2), encoding="utf-8")
        return {"eval": rep, "log": [f"evaluate: precision={rep.precision} coverage={rep.coverage} "
                                     f"(correct {rep.named_correct}, wrong {rep.named_wrong}, "
                                     f"NA ok {rep.na_correct}, missed {rep.na_missed}"
                                     f"{' ' + str(rep.missed_by_reason) if rep.missed_by_reason else ''})"]}

    # -- edges ---------------------------------------------------------------
    def route_start(s: RunState) -> str:
        return "update" if s.phase == "apply" else "clean"

    def route_after_match(s: RunState) -> str:
        return "propose" if any(matcher.needs_proposal(m) for m in s.matches) else "write"

    def route_after_packet(s: RunState) -> str:
        return END if s.status == "awaiting_review" else "write"

    g = StateGraph(RunState)
    for name, fn in [("clean", clean), ("match", match), ("propose", propose), ("verify", verify),
                     ("packet", packet), ("update", update), ("write", write), ("evaluate", evaluate)]:
        g.add_node(name, fn)
    g.add_conditional_edges(START, route_start, ["clean", "update"])
    g.add_edge("clean", "match")
    g.add_conditional_edges("match", route_after_match, ["propose", "write"])
    g.add_edge("propose", "verify")
    g.add_edge("verify", "packet")
    g.add_conditional_edges("packet", route_after_packet, [END, "write"])
    g.add_edge("update", "write")
    g.add_edge("write", "evaluate")
    g.add_edge("evaluate", END)
    return g.compile()


def save_state(state: RunState, run_dir: Path) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "state.json").write_text(state.model_dump_json(indent=1), encoding="utf-8")


def load_state(run_dir: Path) -> RunState:
    return RunState.model_validate_json((run_dir / "state.json").read_text(encoding="utf-8"))
