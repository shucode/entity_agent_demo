"""Command line.

    entity-agent [--work work] run <pack> [--llm stub|live] [--trace]
        Clean -> match -> propose -> verify -> write a review packet, then stop.
        (If nothing is unmatched it goes straight on to write + evaluate.)

    entity-agent apply <run_dir> --reviewer NAME [--accept-recommended] [--trace]
        Read the filled-in packet, update the registry (new version), write the
        output table, evaluate. --trace adds the final scores to the run's trace.

    entity-agent evals <run_dir>... [--no-phoenix]
        Score saved runs against the pack labels and log the evals to Phoenix
        (e.g. for runs traced before evals existed).

    entity-agent registry <pack> [--work work] [--rollback N]
        Show registry versions / roll back.
"""
from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path

from . import trace_evals, tracing, versions
from .graph import RunContext, RunState, build_graph, load_state, save_state
from .knowledge import load_pack, load_records
from .llm import make_llm
from .registry import RegistryStore
from .steps.review import read_decisions


def _work_dir(work: str, pack_name: str) -> Path:
    return Path(work).resolve() / pack_name


def _print_log(state: RunState, start: int = 0) -> None:
    for line in state.log[start:]:
        print("  " + line)


def _maybe_trace(args: argparse.Namespace) -> None:
    if getattr(args, "trace", False):
        print(f"tracing to {tracing.enable()} (open http://localhost:6006)")


def cmd_run(args: argparse.Namespace) -> int:
    _maybe_trace(args)
    pack = load_pack(args.pack)
    wd = _work_dir(args.work, pack.task.name)
    run_id = datetime.now().strftime("r%Y%m%d-%H%M%S")
    run_dir = wd / "runs" / run_id
    ctx = RunContext(pack=pack, store=RegistryStore(wd / "registry"), run_dir=run_dir, llm=make_llm(args.llm))
    vers = versions()
    state = RunState(run_id=run_id, pack_root=str(pack.root), llm_kind=args.llm, records=load_records(pack),
                     versions=vers)
    print(f"run {run_id} on pack '{pack.task.name}' ({len(state.records)} records, llm={args.llm}; "
          f"proposer {vers['proposer']}, commit {vers['commit']})")
    with tracing.run_attributes(pack.task.name, args.llm, vers):
        out = build_graph(ctx).invoke(state, config={"run_name": tracing.run_label(run_id, pack.task.name, args.llm, vers)})
    state = RunState.model_validate(out)
    save_state(state, run_dir)
    _print_log(state)
    _evals(run_dir, args, tracing.enabled())
    if state.status == "awaiting_review":
        print(f"\nNext: fill in 'decision' in {run_dir / 'review_packet.csv'}, then:\n"
              f"  entity-agent apply {run_dir} --reviewer <you>   [--accept-recommended]")
    return 0


def cmd_apply(args: argparse.Namespace) -> int:
    run_dir = Path(args.run_dir).resolve()
    state = load_state(run_dir)
    if state.status != "awaiting_review":
        print(f"run is '{state.status}', not awaiting review", file=sys.stderr)
        return 1
    pack = load_pack(state.pack_root)
    store = RegistryStore(_work_dir(args.work, pack.task.name) / "registry")
    latest = store.load().version
    if latest != state.registry_version:
        print(f"registry is now v{latest} but this run proposed against v{state.registry_version}; "
              "start a new run instead", file=sys.stderr)
        return 1
    decisions, pending = read_decisions(run_dir / "review_packet.csv", args.accept_recommended, args.reviewer)
    if pending:
        print(f"  {len(pending)} proposal(s) left undecided (stay unmatched for now): {', '.join(pending)}")
    before = len(state.log)
    state = state.model_copy(update={"phase": "apply", "decisions": decisions, "pending": pending})
    ctx = RunContext(pack=pack, store=store, run_dir=run_dir, llm=None)
    state = RunState.model_validate(build_graph(ctx).invoke(state))
    save_state(state, run_dir)
    _print_log(state, before)
    _evals(run_dir, args, args.trace)
    return 0


def _evals(run_dir: Path, args: argparse.Namespace, to_phoenix: bool) -> None:
    try:
        for line in trace_evals.evaluate_run(run_dir, args.work, to_phoenix):
            print("  " + line)
    except Exception as e:  # noqa: BLE001 -- evals must never break a run
        print(f"  evals failed: {type(e).__name__}: {e}", file=sys.stderr)


def cmd_evals(args: argparse.Namespace) -> int:
    for d in args.run_dir:
        print(d)
        _evals(Path(d).resolve(), args, not args.no_phoenix)
    return 0


def cmd_registry(args: argparse.Namespace) -> int:
    pack = load_pack(args.pack)
    store = RegistryStore(_work_dir(args.work, pack.task.name) / "registry")
    if args.rollback is not None:
        snap = store.rollback(args.rollback)
        print(f"rolled back: new version v{snap.version} = copy of v{args.rollback}")
        return 0
    snap = store.load()
    print(f"registry '{pack.task.name}' v{snap.version} ({snap.change_note}); versions: {store.versions()}")
    for e in snap.entities:
        print(f"  {e.entity_id} [{e.status.value:9}] {e.standard_name}  rules={[r.label() for r in e.rules]}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="entity-agent", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", default="work", help="folder for registries and runs (default: ./work)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("pack")
    r.add_argument("--llm", default="stub", choices=["stub", "live"])
    r.add_argument("--trace", action="store_true", help="send the run's steps to a local Phoenix viewer")
    a = sub.add_parser("apply")
    a.add_argument("run_dir")
    a.add_argument("--reviewer", help="your name (required for decisions without a reviewer column)")
    a.add_argument("--accept-recommended", action="store_true",
                   help="fill empty decisions from clear recommendations (accept/reject); 'review' rows stay pending")
    a.add_argument("--trace", action="store_true", help="add the final output scores to the run's trace in Phoenix")
    e = sub.add_parser("evals")
    e.add_argument("run_dir", nargs="+")
    e.add_argument("--no-phoenix", action="store_true", help="only score and write proposal_eval.json")
    g = sub.add_parser("registry")
    g.add_argument("pack")
    g.add_argument("--rollback", type=int)
    args = ap.parse_args(argv)
    return {"run": cmd_run, "apply": cmd_apply, "evals": cmd_evals, "registry": cmd_registry}[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
