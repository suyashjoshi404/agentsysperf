"""Offline tests for the Modal recorder's local worker."""
import json
import shlex
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from examples import qwen_batch as batch
from src.benchmarks.terminal_bench.dataset import TerminalBenchTask
from src.run_driver import RunConfig, RunSummary


class BatchTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "my batch.jsonl"

    def test_selection(self):
        task = TerminalBenchTask("terminal-bench/a", "instruction")
        for options, limit in [({}, 5), ({"num_tasks": 2}, 2), ({"full": True}, None),
                               ({"tasks": ["a"]}, None)]:
            with patch.object(batch, "load_tasks_from_harbor_registry", return_value=[task]) as load, \
                    patch.object(batch.SQLiteResultStore, "open"), patch.object(batch, "export"), \
                    patch.object(batch, "run_benchmark", return_value=RunSummary("id", 1, 0, 0, "")) as run:
                batch.run(dict(fixture=str(self.path), **options))
                self.assertEqual(load.call_args.kwargs["limit"], limit)
                self.assertEqual(run.call_args.args[0].max_turns, 200)
                self.assertEqual(run.call_args.args[0].preresolved_tasks, [task])

    def test_split_and_replay(self):
        cfg = RunConfig(fixture=self.path, max_turns=50, model="openai/qwen-local")
        entries = [dict(trial_key=k, turn=0, response={"choices": [{"message": {}}]})
                   for k in ["y", "x", "z"]]
        self.path.write_text("".join(json.dumps(e) + "\n" for e in entries))
        results = [dict(task_id="B", num_turns=1, passed=False),
                   dict(task_id="A", num_turns=1, passed=True),
                   dict(task_id="C", num_turns=2, passed=False)]
        with self.assertRaisesRegex(RuntimeError, "Incomplete"):
            batch.export(cfg, {"x": "A", "y": "B", "z": "C"}, results)
        paths = batch.output_paths(self.path)
        manifest = json.loads(paths["manifest"].read_text())
        self.assertEqual(manifest["tasks"][2]["status"], "incomplete")
        for status, key, task in [("passed", "x", "A"), ("failed", "y", "B")]:
            self.assertEqual(json.loads(paths[status].read_text())["trial_key"], key)
            args = shlex.split(manifest["replay"][status])
            self.assertEqual(args[0], ".venv/bin/agentsysperf")
            self.assertEqual(args[args.index("--tasks") + 1], task)
            self.assertEqual(args[-1], str(paths[status]))
        with self.assertRaises(FileExistsError):
            batch.run(dict(fixture=str(self.path)))
