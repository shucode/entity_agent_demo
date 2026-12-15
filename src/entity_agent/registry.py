"""Registry store: the entity dataset, versioned as plain files.

Layout (one folder per pack run area):

    registry/
      (v0 = empty registry, cold start; no file)
      v0001.yaml   # after the first approved review
      ...
      CHANGELOG.md

Every change writes a NEW full snapshot (files are small; a full copy is the
simplest thing that makes rollback trivial). Nothing is edited in place.
Rollback = `rollback(to_version)` which copies an old snapshot forward as the
newest version, so history is never rewritten.

Write rule: agents never call this module. Only the Registry updater does,
and only with decisions a human made.
"""
from __future__ import annotations

import re
from pathlib import Path

import yaml

from .contracts import (
    Decision,
    Entity,
    MatchRule,
    NonEntity,
    Proposal,
    ProposalAction,
    RegistrySnapshot,
    ReviewDecision,
    Status,
    utcnow,
)

_VERSION_FILE = re.compile(r"^v(\d{4})\.yaml$")


class RegistryStore:
    def __init__(self, folder: str | Path):
        self.folder = Path(folder)

    # -- read ---------------------------------------------------------------
    def versions(self) -> list[int]:
        if not self.folder.exists():
            return []
        return sorted(int(m.group(1)) for p in self.folder.iterdir() if (m := _VERSION_FILE.match(p.name)))

    def load(self, version: int | None = None) -> RegistrySnapshot:
        """Load a version (default: latest). An empty folder = empty registry v0."""
        versions = self.versions()
        v = (versions[-1] if versions else 0) if version is None else version
        if v == 0:
            return RegistrySnapshot()  # v0 = the empty registry (cold start); never stored as a file
        with open(self.folder / f"v{v:04d}.yaml", encoding="utf-8") as f:
            return RegistrySnapshot.model_validate(yaml.safe_load(f))

    # -- write --------------------------------------------------------------
    def save(self, snap: RegistrySnapshot) -> RegistrySnapshot:
        """Write `snap` as the next version number. Returns the saved snapshot."""
        self.folder.mkdir(parents=True, exist_ok=True)
        latest = (self.versions() or [0])[-1]
        snap = snap.model_copy(update={"version": latest + 1, "created_at": utcnow()})
        path = self.folder / f"v{snap.version:04d}.yaml"
        with open(path, "w", encoding="utf-8") as f:
            yaml.safe_dump(snap.model_dump(mode="json"), f, sort_keys=False, allow_unicode=True)
        with open(self.folder / "CHANGELOG.md", "a", encoding="utf-8") as f:
            f.write(f"- v{snap.version:04d} {snap.created_at:%Y-%m-%d %H:%M} UTC — {snap.change_note}\n")
        return snap

    def rollback(self, to_version: int) -> RegistrySnapshot:
        old = self.load(to_version)
        return self.save(old.model_copy(update={"change_note": f"rollback to v{to_version:04d}"}))


def _next_id(items: list, prefix: str) -> str:
    ids = [getattr(x, "entity_id", None) or getattr(x, "non_entity_id") for x in items]
    nums = [int(i[1:]) for i in ids if i[1:].isdigit()]
    return f"{prefix}{(max(nums) + 1 if nums else 1):04d}"


def _next_entity_id(snap: RegistrySnapshot) -> str:
    return _next_id(snap.entities, "E")


def apply_decisions(
    snap: RegistrySnapshot,
    proposals: list[Proposal],
    decisions: list[ReviewDecision],
) -> tuple[RegistrySnapshot, list[str]]:
    """Registry updater logic (pure: returns a new snapshot, does not save).

    - approve new_entity      -> new entity, status approved
    - approve add_rules       -> rules appended to the target entity
    - reject new_entity       -> entity kept as `not_used` (so the idea isn't re-proposed)
    - reject add_rules        -> remembered on the target entity's note only
    - approve not_entity      -> a NonEntity (its values stay NA in later runs, not re-proposed)
    - reject not_entity       -> nothing stored (the values come back next run)
    - unclear / agent_failed  -> never stored as is: the review step turns a human decision on them into
                                 a new_entity or not_entity proposal first (review.apply_edits)
    Returns (new snapshot, log lines).
    """
    by_id = {p.proposal_id: p for p in proposals}
    entities = [e.model_copy(deep=True) for e in snap.entities]
    work = snap.model_copy(update={"entities": entities, "non_entities": list(snap.non_entities)})
    next_version = snap.version + 1
    log: list[str] = []
    now = utcnow()

    for d in decisions:
        p = by_id.get(d.proposal_id)
        if p is None:
            log.append(f"skip {d.proposal_id}: unknown proposal")
            continue
        if p.action in (ProposalAction.unclear, ProposalAction.agent_failed):
            log.append(f"{p.proposal_id}: {p.action.value} ({d.decision.value}) — nothing to store")
            continue
        if p.action == ProposalAction.not_entity:
            if d.decision != Decision.approve:
                log.append(f"{p.proposal_id}: not_entity rejected — nothing stored")
                continue
            ne = NonEntity(non_entity_id=_next_id(work.non_entities, "N"), kind=p.na_kind, rules=list(p.rules),
                           approved_by=d.reviewer, approved_at=now, note=d.note or p.rationale, version=next_version)
            work.non_entities.append(ne)
            log.append(f"{p.proposal_id}: non-entity {ne.non_entity_id} ({ne.kind.value}) {[r.label() for r in ne.rules]}")
            continue

        if p.action == ProposalAction.new_entity:
            ent = Entity(
                entity_id=_next_entity_id(work),
                standard_name=d.edited_name or p.standard_name or "",
                status=Status.approved if d.decision == Decision.approve else Status.not_used,
                source="proposed",
                rules=list(p.rules),
                parent_id=p.parent_id,
                attributes=dict(p.attributes),
                approved_by=d.reviewer,
                approved_at=now,
                note=d.note or p.rationale,
                version=next_version,
            )
            work.entities.append(ent)
            log.append(f"{p.proposal_id}: {ent.status.value} {ent.entity_id} '{ent.standard_name}'")
            continue

        # add_rules
        target = work.by_id(p.target_entity_id or "")
        if target is None:
            log.append(f"skip {p.proposal_id}: target {p.target_entity_id} not in registry")
            continue
        if d.decision == Decision.approve:
            have = {r.label() for r in target.rules}
            new_rules: list[MatchRule] = [r for r in p.rules if r.label() not in have]
            target.rules.extend(new_rules)
            target.version = next_version
            log.append(f"{p.proposal_id}: +{len(new_rules)} rule(s) on {target.entity_id}")
        else:
            target.note = f"{target.note or ''} | rejected rules {[r.label() for r in p.rules]}: {d.note}".strip(" |")
            log.append(f"{p.proposal_id}: rejected rules for {target.entity_id}")

    work.change_note = f"{len(decisions)} review decision(s)"
    return work, log
