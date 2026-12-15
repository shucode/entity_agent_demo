"""Tracing: send every step of a run to a LOCAL Phoenix server so you can watch it in a browser.

Pattern (OpenTelemetry): the code emits "spans" (one timed box per step: graph node, LLM request, tool call),
nested by who called whom. An exporter ships them to a collector (here Phoenix on localhost), which draws the tree.
LangChain/LangGraph already announce every node, chat-model call and tool call through callbacks; the
OpenInference instrumentor turns those callbacks into spans, so the engine code needs no tracing calls of its own
(except `step()` below, which only gives a group of calls a readable name).

Nothing leaves the machine: the exporter only talks to the local Phoenix server.
  start the viewer:  .venv/Scripts/python scripts/trace_viewer.py   (then open http://127.0.0.1:6006)
  trace a run:       entity-agent run <pack> --trace
Scores (evals) for a traced run are added by trace_evals.py.
"""
from __future__ import annotations

import os
from contextlib import contextmanager
from typing import Any, Callable, Iterator

DEFAULT_ENDPOINT = "http://localhost:6006/v1/traces"
_enabled = False


def enable(project: str = "entity-agent", endpoint: str | None = None) -> str:
    """Turn tracing on for this process. Returns the endpoint used."""
    global _enabled
    try:
        from openinference.instrumentation.langchain import LangChainInstrumentor
        from phoenix.otel import register
    except ImportError as e:
        raise RuntimeError('tracing needs the [trace] extra: pip install -e ".[trace]"') from e
    endpoint = endpoint or os.environ.get("PHOENIX_COLLECTOR_ENDPOINT", DEFAULT_ENDPOINT)
    if not endpoint.startswith(("http://localhost", "http://127.0.0.1")):
        raise RuntimeError(f"tracing endpoint must be local (got {endpoint}); traces contain record values")
    provider = register(project_name=project, endpoint=endpoint, batch=False, verbose=False)
    LangChainInstrumentor().instrument(tracer_provider=provider)
    _enabled = True
    return endpoint


def enabled() -> bool:
    return _enabled


def run_label(run_id: str, pack: str, llm: str, versions: dict[str, str]) -> str:
    return f"run {run_id} · {pack} · {llm} · {versions.get('proposer', '?')} · {versions.get('commit', '?')}"


@contextmanager
def run_attributes(pack: str, llm: str, versions: dict[str, str]) -> Iterator[None]:
    """Stamp every span of a run with its versions (filterable in Phoenix: metadata / tags); runs of one pack
    share a session, so the Sessions tab lists them side by side."""
    if not _enabled:
        yield
        return
    from openinference.instrumentation import using_attributes

    from . import PROPOSER_VERSIONS

    meta = {**versions, "pack": pack, "llm": llm,
            "proposer_change": PROPOSER_VERSIONS.get(versions.get("proposer", ""), "")}
    with using_attributes(session_id=pack, metadata=meta,
                          tags=[versions.get("proposer", "?"), versions.get("commit", "?"), llm]):
        yield


def step(name: str, fn: Callable[[], Any], inputs: dict[str, Any] | None = None,
         metadata: dict[str, Any] | None = None) -> Any:
    """Run fn() as a named step in the trace tree (e.g. "agent C0003"); calls made inside nest under it and
    inherit `metadata` (added to the run's versions, filterable in Phoenix). Without tracing it just calls fn()."""
    if not _enabled:
        return fn()
    from langchain_core.runnables import RunnableLambda

    return RunnableLambda(lambda _: fn(), name=name).invoke(inputs or {}, config={"metadata": metadata or {}})
