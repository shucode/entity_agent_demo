# entity-agent

Raw table in → standardized entity table out. Generic engine + per-domain pack (plain files) + versioned registry.
Engineering architecture: `docs/ARCHITECTURE_ENGINEERING.md`. Demo deck: `docs/deck/entity-agent-demo.pptx` (PDF alongside) (rebuild with `python docs/deck/build_deck.py`, needs python-pptx).

This is a demo copy: it runs fully offline with a stub LLM. To use a real model, return a LangChain chat model
(with tool calling) from `make_live_llm()` in `src/entity_agent/llm.py` and pass `--llm live`.

## Setup
```bash
python -m venv .venv
.venv/Scripts/python -m pip install -e ".[dev]"
```

## Run (offline stub LLM)
```bash
.venv/Scripts/entity-agent run packs/_tiny                 # clean → match → propose → verify → review packet, stops
# open work/tiny/runs/<run_id>/review_packet.csv, fill `decision` (approve / reject / not_entity) for the rows you decide
.venv/Scripts/entity-agent apply work/tiny/runs/<run_id> --reviewer <you> [--accept-recommended]
.venv/Scripts/entity-agent registry packs/_tiny            # show registry; --rollback N to roll back
.venv/Scripts/python -m pytest -q
```
`--accept-recommended` fills only EMPTY decisions on clear rows (accept → approve, reject → reject); `review` rows
always need a person. To fix a half-right proposal, put corrected rules in `edited_rules` (separated by `;`, same
format as the `rules` column, e.g. `exact:GO[category=language]`) and approve; the Verifier re-checks them, and a
rejected edit is not applied (the row stays pending). Live runs: `--llm live` once `make_live_llm()` returns a real model.

**NA is never one bucket.** Each packet row has an `action`: `new_entity` / `add_rules` (a name), `not_entity`
(`na_kind` noise or generic; approve it and the registry remembers those values as negative cases, so later runs
leave them NA without asking and the agent sees them as examples), `unclear` (the agent couldn't prove an entity) or
`agent_failed` (step budget ran out or the LLM call failed). `unclear` / `agent_failed` always need a person: answer
`not_entity`, or `approve` with `edited_name` + `edited_rules`. Any row can also be answered `not_entity`. Empty
values are NA without asking. Every NA output row has an `na_reason` (`empty`, `not_entity`, `ambiguous`,
`awaiting_review`, `agent_unsure`, `agent_failed`, `rejected`, `left_out`, `not_proposed`), and the eval splits
missed rows by that reason. Packs can seed negative cases for the agent in `kb.yaml` `not_entity_examples`.

**Few LLM requests.** Code answers generic-only clusters, runs the usual checks, and flags risky clusters (values
that also appear outside the cluster, collide with or resemble a registry name, are very short, or whose context
differs inside the cluster). Easy clusters go `batch_size` (task.yaml, default 8; 0 = off) per request with no tools;
an answer that fails the code check goes to the tool-calling agent, as do the risky clusters. Estimate a pack's
request count offline: `.venv/Scripts/python scripts/simulate_requests.py <pack> <recorded_run_dir>`.

**Watch a run (local tracing).** `pip install -e ".[trace]"`, start the viewer with
`.venv/Scripts/python scripts/trace_viewer.py` (Phoenix on http://127.0.0.1:6006; no telemetry, nothing fetched from
the internet, data in `work/phoenix`), then add `--trace` to `run`. Each run is a tree: graph steps → batch / agent
per cluster → every LLM request (full prompt, reply, tokens, seconds) and tool call (arguments, result).

**Evals (how good was the run?).** Every run scores its proposals against the pack labels *as if a reviewer accepted
them all* (plain code, no extra LLM requests) and prints one line. With `--trace` the scores go to Phoenix too:
- **Traces tab:** each `batch` / `agent` step gets `proposal_correct` (correct / partly / abstained / wrong, score =
  share of its records right, explanation = what went wrong). The run's root span gets `proposal_precision`,
  `proposal_coverage`, `llm_requests` and `tokens`; `apply ... --trace` adds the final `output_precision` / `output_coverage`.
- **Datasets tab:** a dataset "`<pack>` clusters @ registry vN", with one experiment per run. Select two experiments
  and click Compare to see, cluster by cluster, how proposer versions differ.

Back-fill runs traced before evals existed: `entity-agent --work W evals <run_dir>...`.

**Versions.** Every run records the proposer version and the git commit (`state.json`, the trace name, the experiment
name). When you change how the Proposer works, add a line to `PROPOSER_VERSIONS` in `src/entity_agent/__init__.py`
and point `PROPOSER_VERSION` at it; never edit old lines.

## Layout
```
src/entity_agent/
  contracts.py      Pydantic models for every step's input/output
  knowledge.py      pack loader: task.yaml + knowledge/ (kb.yaml, guide.md, decisions.yaml)
  registry.py       versioned registry files + Registry updater logic
  llm.py, stub.py   LLM interface: offline stub / live-model placeholder, structured output helper
  graph.py          LangGraph workflow (two phases around the human review)
  steps/            cleaner, matcher, proposer, verifier, review, writer, evaluator
  tracing.py        local Phoenix tracing; trace_evals.py: evals on the trace + experiments
  cli.py
packs/<name>/       one domain: task.yaml, knowledge/, data/, labels.csv (synthetic only)
work/               (gitignored) registries + run folders
```
