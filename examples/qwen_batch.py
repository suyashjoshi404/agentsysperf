"""Local AgentSysPerf worker for modal_qwen_record.py. No Modal dependency."""
import json
import logging
import shlex
import sys
from pathlib import Path

from src.agent_loops.litellm_terminal_loop import LiteLLMTerminalAgentLoop
from src.benchmarks.terminal_bench.harbor_loader import load_tasks_from_harbor_registry
from src.run_driver import RunConfig, run_benchmark
from src.storage.sqlite_store import SQLiteResultStore


def output_paths(path):
    return {
        "all": path,
        "passed": path.with_suffix(".passed.jsonl"),
        "failed": path.with_suffix(".failed.jsonl"),
        "manifest": path.with_suffix(".manifest.json"),
    }


def export(cfg, trials, results):
    paths = output_paths(cfg.fixture)
    rows = {r["task_id"]: r for r in results}
    grouped = {key: [] for key in trials}
    if cfg.fixture.exists():
        with cfg.fixture.open() as source:
            for line in source:
                entry = json.loads(line)
                grouped[entry["trial_key"]].append(entry)

    manifest = dict(run_id=cfg.run_id, model=cfg.model, max_turns=cfg.max_turns,
                    tasks=[], replay={})
    for key, task_id in trials.items():
        entries = grouped[key]
        row = rows.get(task_id, {})
        complete = bool(entries) and row.get("num_turns") == len(entries) and all(
            e["turn"] == i and e.get("response", {}).get("choices")
            for i, e in enumerate(entries)
        )
        outcome = ("passed" if row.get("passed") else "failed") if complete else "incomplete"
        manifest["tasks"].append(dict(task=task_id, trial_key=key, status=outcome,
                                      recorded_turns=len(entries)))
        print(f"{task_id}: {outcome}, {len(entries)} recorded turns")

    for outcome in ("passed", "failed"):
        tasks = [t for t in manifest["tasks"] if t["status"] == outcome]
        with paths[outcome].open("x") as out:
            for t in tasks:
                for entry in grouped[t["trial_key"]]:
                    out.write(json.dumps(entry) + "\n")
        if tasks:
            cmd = shlex.join([
                ".venv/bin/agentsysperf", "run", "-b", "terminal-bench", "--tasks",
                ",".join(t["task"] for t in tasks), "--model", cfg.model,
                "--max-turns", str(cfg.max_turns), "--replay", str(paths[outcome]),
            ])
            manifest["replay"][outcome] = cmd
            print(f"Replay {outcome} tasks:\n{cmd}")

    with paths["manifest"].open("x") as out:
        json.dump(manifest, out, indent=2)
    print(f"Manifest: {paths['manifest']}")
    if any(t["status"] == "incomplete" for t in manifest["tasks"]):
        raise RuntimeError("Incomplete tasks excluded from replay. See manifest and run logs.")


def run(config):
    from src.replay.proxy import _trial_key

    config = dict(config, fixture=Path(config["fixture"]))
    cfg = RunConfig(**config, replay_mode="record")
    for path in output_paths(cfg.fixture).values():
        if path.exists():
            raise FileExistsError(f"Choose a fresh --fixture. Already exists: {path}")
    cfg.fixture.parent.mkdir(parents=True, exist_ok=True)
    names = [f"terminal-bench/{name}" for name in cfg.tasks] if cfg.tasks else None
    tasks = list(load_tasks_from_harbor_registry(
        dataset_name=cfg.dataset_name, ref=cfg.dataset_ref, task_names=names,
        limit=None if names or cfg.full else (cfg.num_tasks or 5),
    ))
    if names:
        by_name = {t.task_id: t for t in tasks}
        missing = set(names) - by_name.keys()
        if missing:
            raise ValueError(f"Unknown tasks: {sorted(missing)}")
        tasks = [by_name[name] for name in names]
    if not tasks:
        raise ValueError("No Terminal-Bench tasks found.")
    # Match the proxy's exact prompt hash, never the order of DB rows or responses.
    trials = {}
    for task in tasks:
        messages = LiteLLMTerminalAgentLoop._build_initial_conversation(task.instruction)
        trials[_trial_key(messages)] = task.task_id
    if len(trials) != len(tasks):
        raise ValueError("Duplicate trial keys. Record these tasks separately.")
    cfg.preresolved_tasks = tasks
    print("Selected:", ", ".join(trials.values()), flush=True)
    store = SQLiteResultStore.open()
    summary = run_benchmark(cfg, store=store)
    cfg.run_id = summary.run_id
    print(f"Run {summary.run_id}: {summary.passed}/{summary.total} passed.")
    export(cfg, trials, store.query_tasks(summary.run_id))


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING)
    run(json.loads(sys.argv[1]))
