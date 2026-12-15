"""Estimate how many LLM requests a run sends -- offline, no network.

How: run the REAL engine (clustering, code shortcuts, pre-computed checks, the agent loop, the request
counter), but swap the LLM for a ReplayChatModel. Wherever the real model would be asked, the replay model
returns the tool calls the REAL live model made for that cluster in an earlier run (read from that run's
log). So the engine side is exact; the model side is "what the model did last time".

What it can and cannot tell you:
- exact:   requests saved by code (generic-only clusters, stop-after-failures), and request sizes
- assumed: how the real model reacts to pre-computed checks / "batch your calls" (we apply a policy to the
           recorded sequence: drop the checks already in the payload, group look-ups into one turn).
           Only a real run shows whether the model actually behaves that way.

Usage:
  python scripts/simulate_requests.py packs/event_names <recorded_run_dir>
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from entity_agent.contracts import MatchResult, RegistrySnapshot
from entity_agent.knowledge import load_pack, load_records
from entity_agent.steps import cleaner, matcher, proposer
from entity_agent.steps.proposer_tools import ToolBox
from entity_agent.stub import _propose_batch, _propose_entity

LOOKUPS = {"search_registry", "probe_rule", "check_collision", "generic_test"}
PRECOMPUTED = ("search_registry", "generic_test", "probe_rule", "check_collision")  # first of each = what precomputed_checks covers


def recorded_sequences(run_dir: Path) -> list[tuple[str, list[str]]]:
    state = json.loads((run_dir / "state.json").read_text(encoding="utf-8"))
    out = []
    for line in state["log"]:
        m = re.match(r"(C\d+): agent used (?:\d+ request\(s\), )?\d+ tool call\(s\): (.*)", line)
        if m:
            out.append((m.group(1), [t.strip() for t in m.group(2).split(",") if t.strip()]))
    return out


def plan_turns(seq: list[str], precomputed: bool, batched: bool) -> list[list[str]]:
    """Turn the recorded tool sequence into the turns (= requests) the model would take under a policy."""
    seq = list(seq)
    if precomputed:
        for name in PRECOMPUTED:
            if name in seq:
                seq.remove(name)
    if not batched:
        return [[t] for t in seq]
    turns: list[list[str]] = []
    for t in seq:
        if t in LOOKUPS and turns and all(x in LOOKUPS for x in turns[-1]):
            turns[-1].append(t)  # consecutive look-ups go out together in one turn
        else:
            turns.append([t])
    return turns


class ReplayChatModel(BaseChatModel):
    """Plays back recorded tool-call sequences (per cluster key); counts requests and their size."""

    by_key: dict[str, list[str]] = {}  # current cluster id -> recorded tool sequence
    fallback: list[str] = []
    precomputed: bool = False
    batched: bool = False
    fail: bool = False  # simulate a refusing LLM endpoint (HTTP 429) on every request
    sizes: list[int] = []  # characters sent per request

    @property
    def _llm_type(self) -> str:
        return "replay"

    def bind_tools(self, tools: Any, **kwargs: Any) -> "ReplayChatModel":
        return self

    def _generate(self, messages: list[BaseMessage], stop=None, run_manager=None, **kw) -> ChatResult:
        self.sizes.append(sum(len(str(m.content)) + len(json.dumps(getattr(m, "tool_calls", None) or [])) for m in messages))
        if self.fail:
            raise RuntimeError("simulated 429 Too Many Requests")
        payload = json.loads(str(next(m for m in messages if isinstance(m, HumanMessage)).content))
        if "clusters" in payload:  # a batch request (no tools): one JSON answer for all its clusters
            return ChatResult(generations=[ChatGeneration(message=AIMessage(content=json.dumps(_propose_batch(payload))))])
        cluster = payload["cluster"]
        values = cluster["clean_values"]
        head = max(values, key=lambda v: (values[v], -len(v), v))
        turns = plan_turns(self.by_key.get(cluster["cluster_id"], self.fallback), self.precomputed, self.batched)
        i = sum(isinstance(m, AIMessage) for m in messages)
        names = turns[i] if i < len(turns) else ["draft_candidate"]
        args = {
            "search_registry": {"query": head}, "generic_test": {"text": head},
            "probe_rule": {"kind": "exact", "value": head}, "check_collision": {"kind": "exact", "value": head},
            "impact_diff": {"action": "new_entity", "standard_name": head, "rules": [{"kind": "exact", "value": head}]},
        }
        calls = [{"name": n, "args": args.get(n) or _propose_entity(payload), "id": f"r{i}-{k}"} for k, n in enumerate(names)]
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content="", tool_calls=calls))])


def world(pack_dir: str):
    pack = load_pack(pack_dir)
    recs = cleaner.clean_records(load_records(pack), pack.kb.cleaning)
    before = matcher.match_all(recs, [], pack.kb.cleaning)
    return pack, recs, before


def key_map(run_dir: Path, pack, recs, before) -> dict[str, list[str]]:
    """Recorded cluster id -> cluster key. Older runs also clustered empty values; rebuild whichever matches."""
    seqs = recorded_sequences(run_dir)
    sim = pack.task.cluster_similarity
    for variant in (before, [MatchResult(record_id=m.record_id) for m in before]):  # current / pre-"empty" rule
        clusters = proposer.cluster_unmatched(recs, variant, sim)
        if len(clusters) == len(seqs):
            ids = {c.cluster_id: c.key for c in clusters}
            return {ids[cid]: seq for cid, seq in seqs if cid in ids}
    raise SystemExit(f"recorded run has {len(seqs)} clusters; can't line them up with this pack's clustering")


def simulate(pack, recs, before, by_key, *, code_shortcut, precomputed, batched, batch_size=0, fail=False) -> dict[str, Any]:
    clusters = proposer.cluster_unmatched(recs, before, pack.task.cluster_similarity)
    seqs = sorted(by_key.values(), key=len)
    by_id = {c.cluster_id: by_key[c.key] for c in clusters if c.key in by_key}
    llm = ReplayChatModel(by_key=by_id, fallback=seqs[len(seqs) // 2], precomputed=precomputed, batched=batched,
                          fail=fail, sizes=[])
    real_generic, real_first, real_max = proposer.all_generic, ToolBox.first_checks, proposer.MAX_FAILURES_IN_A_ROW
    try:
        if not code_shortcut:  # "before" = the old code: no shortcut, no stop-after-failures
            proposer.MAX_FAILURES_IN_A_ROW = 10**9
        if not code_shortcut:
            proposer.all_generic = lambda c, kb: False
        if not precomputed:
            ToolBox.first_checks = lambda self, top=6: {}
        props, log = proposer.propose(clusters, recs, RegistrySnapshot(), pack.kb, llm, pack.task.max_clusters_per_run,
                                      before=before, context_columns=pack.task.context_columns, batch_size=batch_size)
    finally:
        proposer.all_generic, ToolBox.first_checks, proposer.MAX_FAILURES_IN_A_ROW = real_generic, real_first, real_max
    if not fail:
        bad = [line for line in log if "agent_failed" in line or "invalid proposal" in line]
        assert not bad, bad  # a replay error would look like an LLM failure and skew the counts
    n = len(llm.sizes)
    return {"requests": n, "chars_sent": sum(llm.sizes), "avg_chars": round(sum(llm.sizes) / n) if n else 0,
            "largest": max(llm.sizes, default=0), "summary": log[0]}


def main(pack_dir: str, run_dir: str) -> None:
    pack, recs, before = world(pack_dir)
    by_key = key_map(Path(run_dir), pack, recs, before)
    print(f"{pack_dir}: replaying {len(by_key)} recorded clusters from {Path(run_dir).name}\n")
    rows = [
        ("before today's changes", dict(code_shortcut=False, precomputed=False, batched=False)),
        ("+ generic-only answered by code", dict(code_shortcut=True, precomputed=False, batched=False)),
        ("+ pre-computed checks (assumed: model skips them)", dict(code_shortcut=True, precomputed=True, batched=False)),
        ("+ batched look-ups (assumed: model follows)", dict(code_shortcut=True, precomputed=True, batched=True)),
        (f"+ easy clusters {pack.task.batch_size} per request (no tools)",
         dict(code_shortcut=True, precomputed=True, batched=True, batch_size=pack.task.batch_size)),
    ]
    print(f"{'scenario':52} {'requests':>8} {'~tokens sent':>13} {'avg/request':>12}")
    for name, opts in rows:
        r = simulate(pack, recs, before, by_key, **opts)
        print(f"{name:52} {r['requests']:>8} {r['chars_sent'] // 4:>13,} {r['avg_chars'] // 4:>12,}")
    print("\nLLM endpoint refusing every call (429); assuming the client retries each request up to 3x:")
    old = simulate(pack, recs, before, by_key, code_shortcut=False, precomputed=False, batched=False, fail=True)
    print(f"  before: every cluster tried          -> {old['requests']} requests x3 = {old['requests'] * 3} HTTP attempts")
    new = simulate(pack, recs, before, by_key, code_shortcut=True, precomputed=True, batched=True,
                   batch_size=pack.task.batch_size, fail=True)
    print(f"  now:    stop after 3 failures in a row -> {new['requests']} requests x3 = {new['requests'] * 3} HTTP attempts")
    print("\n(tokens ~ characters / 4; every request resends the whole conversation so far)")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
