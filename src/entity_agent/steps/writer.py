"""Writer (code): approved registry -> output table with explain columns.

Outputs, per run folder:
- output.csv          one row per input record (NA = empty standard_value)
- output.sql          CREATE TABLE + INSERT for the output (written via a service account later)
- lookup.sql          CREATE TABLE + INSERT of the registry's match rules (clean value -> entity)

The standard value is rendered with the knowledge base's output template:
  {standard_name} {entity_id} {attr.<name>} {ctx.<field>}
  [ ... ]  = optional part, dropped when any field inside it is empty
  e.g. "{standard_name}[ : {ctx.region}]"
"""
from __future__ import annotations

import csv
import re
from pathlib import Path
from typing import Any

from ..contracts import (CleanRecord, Cluster, Decision, Entity, MatchResult, OutputRow, Proposal, ProposalAction,
                         RegistrySnapshot, ReviewDecision)
from .matcher import entity_rules

_FIELD = re.compile(r"\{([a-z_]+(?:\.[A-Za-z0-9_]+)?)\}")
_OPTIONAL = re.compile(r"\[([^\[\]]*)\]")


def render(template: str, entity: Entity, rec: CleanRecord) -> str:
    def value(key: str) -> str:
        if key.startswith("attr."):
            v: Any = entity.attributes.get(key[5:], "")
        elif key.startswith("ctx."):
            v = rec.context.get(key[4:], "")
        else:
            v = getattr(entity, key, "")
        return "" if v is None else str(v).strip()

    def optional(m: re.Match[str]) -> str:
        part = m.group(1)
        return "" if any(not value(k) for k in _FIELD.findall(part)) else part

    return _FIELD.sub(lambda m: value(m.group(1)), _OPTIONAL.sub(optional, template)).strip()


NA_CODES = {
    "empty": "the value is empty",
    "not_entity": "approved as not an entity (noise or generic words)",
    "ambiguous": "rules of two entities tie",
    "awaiting_review": "a proposal covers it; no human decision yet",
    "agent_unsure": "the agent could not prove an entity; a human decides",
    "agent_failed": "the agent gave no usable answer; a human decides",
    "rejected": "the reviewer rejected the proposal",
    "left_out": "the approved proposal's rules skip it",
    "not_proposed": "no rule matched and no proposal was made (e.g. cluster budget)",
}


def na_reasons(matches: list[MatchResult], clusters: list[Cluster], proposals: list[Proposal],
               decisions: list[ReviewDecision], pending: list[str]) -> dict[str, str]:
    """record_id -> "<code>: <detail>" for every NA record (codes in NA_CODES)."""
    cluster_of = {rid: c.cluster_id for c in clusters for rid in c.record_ids}
    prop_of = {p.cluster_id: p for p in proposals}
    decided = {d.proposal_id: d for d in decisions}
    waiting = set(pending)
    out: dict[str, str] = {}
    for m in matches:
        if m.entity_id is not None:
            continue
        if m.method == "empty":
            out[m.record_id] = "empty"
        elif m.method == "non_entity":
            out[m.record_id] = f"not_entity: {m.candidates[0] if m.candidates else ''} {m.rule or ''}".rstrip()
        elif m.method == "ambiguous":
            out[m.record_id] = f"ambiguous: {', '.join(m.candidates)}"
        elif (p := prop_of.get(cluster_of.get(m.record_id, ""))) is None:
            out[m.record_id] = "not_proposed"
        else:
            d = decided.get(p.proposal_id)
            tag = f"{p.proposal_id} {p.action.value}"
            if d is None or p.proposal_id in waiting:
                code = {ProposalAction.unclear: "agent_unsure", ProposalAction.agent_failed: "agent_failed"}.get(p.action, "awaiting_review")
                out[m.record_id] = f"{code}: {tag}" + (f" ({p.rationale[:80]})" if code != "awaiting_review" and p.rationale else "")
            elif d.decision == Decision.reject:
                out[m.record_id] = f"rejected: {tag}"
            else:
                out[m.record_id] = f"left_out: {tag}" + (f" ({p.leave_out_reason[:80]})" if p.leave_out_reason else "")
    return out


def build_rows(recs: list[CleanRecord], matches: list[MatchResult], snap: RegistrySnapshot,
               template: str, run_id: str, reasons: dict[str, str] | None = None) -> list[OutputRow]:
    rows = []
    for rec, m in zip(recs, matches):
        e = snap.by_id(m.entity_id) if m.entity_id else None
        rows.append(OutputRow(
            record_id=rec.record_id, raw_value=rec.raw_value, clean_value=rec.clean_value,
            standard_value=render(template, e, rec) if e else None,
            entity_id=e.entity_id if e else None, standard_name=e.standard_name if e else None,
            match_rule=m.rule, match_method=m.method, entity_source=e.source if e else None,
            na_reason=None if e else (reasons or {}).get(rec.record_id, "not_proposed"),
            registry_version=snap.version, run_id=run_id,
        ))
    return rows


def _sql_str(v: Any) -> str:
    return "NULL" if v is None else "'" + str(v).replace("'", "''") + "'"


def _insert_sql(table: str, cols: list[str], rows: list[list[Any]]) -> str:
    ddl = f"CREATE OR REPLACE TABLE {table} (\n  " + ",\n  ".join(f"{c} VARCHAR" for c in cols) + "\n);\n"
    if not rows:
        return ddl
    values = ",\n".join("  (" + ", ".join(_sql_str(v) for v in r) + ")" for r in rows)
    return ddl + f"INSERT INTO {table} ({', '.join(cols)}) VALUES\n{values};\n"


def write_outputs(run_dir: Path, rows: list[OutputRow], snap: RegistrySnapshot, table: str) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    cols = list(OutputRow.model_fields)
    with open(run_dir / "output.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow(r.model_dump())
    (run_dir / "output.sql").write_text(
        _insert_sql(table, cols, [[getattr(r, c) for c in cols] for r in rows]), encoding="utf-8")
    lookup_rows = [
        [e.entity_id, e.standard_name, r.kind.value, r.value, "; ".join(f"{k}={v}" for k, v in r.when.items()) or None, snap.version]
        for e in snap.approved() for r in entity_rules(e)
    ]
    (run_dir / "lookup.sql").write_text(
        _insert_sql(f"{table}_lookup", ["entity_id", "standard_name", "rule_kind", "rule_value", "rule_when", "registry_version"], lookup_rows),
        encoding="utf-8")
