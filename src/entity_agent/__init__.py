"""entity-agent: raw table in -> standardized entity table out. See docs/DESIGN.md."""
from __future__ import annotations

__version__ = "0.1.0"

# How the Proposer asks the LLM. Bump this (add a line, never edit an old one) whenever prompts, tools, routing or
# budgets change, so runs and traces say which behaviour produced them.
PROPOSER_VERSIONS = {
    "p1-agent": "one tool-calling agent per cluster; pre-computed first checks; 12-step budget",
    "p2-batch": "easy clusters 8 per request without tools; risky clusters and failed batch answers go to the agent",
    "p3-draft-first": "draft_candidate runs the impact/collision checks itself (agent drafts first); scoped checks "
                      "pre-computed when context differs; agent gets the rejected batch answer to fix",
    "p4-fold-this-run": "add_rules aimed at an entity proposed earlier in the same run is folded into that "
                        "proposal (code, no requests) instead of being unappliable",
    "p5-same-entity-by-name": "draft_candidate turns add_rules without an approved target (this-run proposal id, "
                              "or only a standard_name) into new_entity with that name, instead of a validation "
                              "error that sends the cluster to the agent",
    "p6-same-name-not-outside": "draft check: records an earlier same-name proposal of this run already claims "
                                "are the same entity, not 'outside this cluster' (no more agent escalation for them)",
    "p7-batch-keeps-checked": "a kept batch answer is stored as draft_candidate checked it (p5's add_rules -> "
                              "new_entity fix was lost on the batch path, giving agent_failed)",
    "p8-target-as-name": "same_entity also reads an entity NAME put in target_entity_id (seen in a live-LLM run)",
    "p9-same-name-as-one": "the same-name check treats ALL earlier same-name proposals of this run as one "
                           "entity (two of them claiming a record was a matcher conflict = nothing claimed)",
}
PROPOSER_VERSION = "p9-same-name-as-one"


def code_version() -> str:
    """Git commit of the engine code (+dirty if src/ has uncommitted changes); 'unknown' outside a git checkout."""
    import subprocess
    from pathlib import Path

    here = Path(__file__).resolve().parent
    try:
        sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=here, capture_output=True, text=True,
                             timeout=5).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--", "."], cwd=here, capture_output=True, text=True,
                               timeout=5).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    return (sha + ("+dirty" if dirty else "")) if sha else "unknown"


def versions() -> dict[str, str]:
    return {"engine": __version__, "proposer": PROPOSER_VERSION, "commit": code_version()}
