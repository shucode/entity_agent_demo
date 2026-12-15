"""Load a domain pack: the task spec + the knowledge base.

A pack is a folder of plain files (no code):

    packs/<name>/
      task.yaml               # which file/columns, where output goes
      knowledge/kb.yaml       # glossary, cleaning, generic terms, attributes, output template
      knowledge/guide.md      # free-text rules/guides, given to the LLM as-is (optional)
      knowledge/decisions.yaml# past decisions to remember (optional)
      data/...                # input table (synthetic in this repo)
      labels.csv              # eval labels (optional)

The engine only knows the *shape* of these files. What they say is the domain.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field

from .contracts import Record


class TaskSpec(BaseModel):
    """'This table, this column, standardize into X, write to Y.'"""

    name: str
    input_path: str  # CSV, relative to the pack folder
    id_column: str
    value_column: str  # the messy column to standardize
    context_columns: list[str] = Field(default_factory=list)  # other columns that help prove identity
    weight_column: str | None = None  # optional: count / $ for "biggest clusters first"
    labels_path: str | None = None  # CSV with id_column + expected standard name ("" = NA)
    label_column: str = "expected_standard_name"
    output_table: str = "standardized_output"  # name used in the generated SQL
    max_clusters_per_run: int = 50  # Proposer budget
    batch_size: int = 8  # easy clusters answered together in ONE request (no tools); 0 = every cluster gets the agent
    cluster_similarity: float = 90.0  # rapidfuzz ratio for merging near-identical unmatched spellings
    borderline_threshold: float | None = 85.0  # fuzzy score that triggers the Matcher's LLM check; None = off


class CleaningConfig(BaseModel):
    """Generic normalization steps; the pack supplies the lists."""

    case: str = "upper"  # upper | lower | none
    replace: dict[str, str] = Field(default_factory=dict)  # literal text -> replacement (before punctuation strip)
    remove_patterns: list[str] = Field(default_factory=list)  # regexes removed from the value (years, codes...)
    noise_terms: list[str] = Field(default_factory=list)  # whole words removed (places, filler)
    strip_punctuation: bool = True
    keep_chars: str = ""  # punctuation to keep when stripping (e.g. "&")


class AttributeSpec(BaseModel):
    description: str = ""
    allowed: list[str] | None = None  # None = free text


class KnowledgeBase(BaseModel):
    domain: str
    glossary: dict[str, str] = Field(default_factory=dict)  # their terms -> engine concepts
    cleaning: CleaningConfig = Field(default_factory=CleaningConfig)
    generic_terms: list[str] = Field(default_factory=list)  # words that are never an entity on their own
    # negative examples written by the pack author: [{value, kind: noise|generic, why}]. Shown to the agent as
    # examples only; they become hard "not an entity" rules once a reviewer approves a not_entity proposal.
    not_entity_examples: list[dict[str, str]] = Field(default_factory=list)
    attributes: dict[str, AttributeSpec] = Field(default_factory=dict)
    output_template: str = "{standard_name}"  # fields: standard_name, entity_id, attr.<x>, ctx.<x>
    guide: str = ""  # free text from guide.md
    decisions: list[dict[str, Any]] = Field(default_factory=list)  # remembered past calls


class Pack(BaseModel):
    root: Path
    task: TaskSpec
    kb: KnowledgeBase

    def path(self, rel: str) -> Path:
        return (self.root / rel).resolve()


def _read_yaml(path: Path) -> Any:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def load_pack(root: str | Path) -> Pack:
    root = Path(root).resolve()
    task = TaskSpec(**_read_yaml(root / "task.yaml"))
    kb_dir = root / "knowledge"
    kb_data = _read_yaml(kb_dir / "kb.yaml")
    if (kb_dir / "guide.md").exists():
        kb_data["guide"] = (kb_dir / "guide.md").read_text(encoding="utf-8")
    if (kb_dir / "decisions.yaml").exists():
        kb_data["decisions"] = _read_yaml(kb_dir / "decisions.yaml").get("decisions", [])
    return Pack(root=root, task=task, kb=KnowledgeBase(**kb_data))


def load_records(pack: Pack) -> list[Record]:
    """Read the input table into Records using the task spec's column roles."""
    import pandas as pd

    t = pack.task
    df = pd.read_csv(pack.path(t.input_path), dtype=str, keep_default_na=False)
    missing = [c for c in [t.id_column, t.value_column, *t.context_columns] if c not in df.columns]
    if missing:
        raise ValueError(f"input is missing columns named in task.yaml: {missing}")
    out = []
    for row in df.to_dict("records"):
        weight = float(row[t.weight_column]) if t.weight_column and row.get(t.weight_column) else 1.0
        out.append(
            Record(
                record_id=row[t.id_column],
                raw_value=row[t.value_column],
                context={c: row[c] for c in t.context_columns},
                weight=weight,
            )
        )
    return out


def load_labels(pack: Pack) -> dict[str, str | None] | None:
    """record_id -> expected standard name (None = NA). None if the pack has no labels."""
    import pandas as pd

    t = pack.task
    if not t.labels_path:
        return None
    df = pd.read_csv(pack.path(t.labels_path), dtype=str, keep_default_na=False)
    return {r[t.id_column]: (r[t.label_column] or None) for r in df.to_dict("records")}
