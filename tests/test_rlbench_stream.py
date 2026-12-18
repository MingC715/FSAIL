"""Exercise session scheduling and aggregation independently of the simulator."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock
from zlib import crc32

import torch

from scripts import rlbench
from topic.ces import DEFAULT_ACTION_HEAD_KEYS
from topic.task_library import add_task, check_next_task, check_rlbench_tasks, new_library, save_library
from topic.eval_r2 import resolve_r2_method


def write_library(path, base, tasks):
    state = {key: torch.ones(1) for key in DEFAULT_ACTION_HEAD_KEYS}
    library = new_library(implementation_version="test", base_checkpoint=base, base_state=state)
    for index, task in enumerate(tasks):
        add_task(
            library, task=task, session=index, source_checkpoint=base, raw_state=state,
            learned_prompt=torch.ones(5, 2), ces_representation=torch.ones(2), training_metadata={},
        )
    save_library(library, path)
    return library


class StreamEvaluationTest(unittest.TestCase):
    def test_train_rejects_incomplete_or_reordered_base_before_launch(self):
        base = rlbench.PROTOCOL["base_tasks"]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model = root / "base.pth"
            torch.save({"model_state": {}}, model)
            for index, tasks in enumerate(([], base[:-1], base[::-1], base + ["reach_target"])):
                with self.subTest(tasks=tasks):
                    path = root / f"tasks-{index}.pth"
                    write_library(path, model, tasks)
                    args = mock.Mock(
                        output=root / "run", method="topic", base_checkpoint=model,
                        base_library=path, order="A",
                    )
                    with mock.patch.object(rlbench, "invoke") as invoke:
                        with self.assertRaises(ValueError):
                            rlbench.train(args)
                        invoke.assert_not_called()
                    self.assertFalse(args.output.exists())

    def test_library_must_match_base_and_exact_session(self):
        base = rlbench.PROTOCOL["base_tasks"]
        tasks = rlbench.PROTOCOL["task_orders"]["A"]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model = root / "base.pth"
            model.write_bytes(b"base")
            path = root / "task_library.pth"
            write_library(path, model, base + tasks[:1])
            digest = rlbench.sha256(model)
            rlbench.check_session(path, digest, "A", 1)
            for key, order, index in ((digest, "A", 2), (digest, "B", 1), ("other", "A", 1)):
                with self.assertRaises(ValueError):
                    rlbench.check_session(path, key, order, index)

    def test_evaluation_rejects_reused_s0_library_before_rollouts(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            state = root / "base.pth"
            state.write_bytes(b"base")
            path = root / "library.pth"
            write_library(path, state, rlbench.PROTOCOL["base_tasks"])
            stream = root / "stream.json"
            sessions = [
                {"task": task, "checkpoint": str(state), "library": str(path)}
                for task in [None] + rlbench.PROTOCOL["task_orders"]["A"]
            ]
            stream.write_text(json.dumps({"sessions": sessions, "base_variant": "standard"}))
            with mock.patch.object(rlbench, "invoke") as invoke:
                with self.assertRaisesRegex(ValueError, "S1"):
                    rlbench.evaluate(mock.Mock(stream=stream))
                invoke.assert_not_called()

    def test_all_allowed_prefixes_and_independent_base_tasks(self):
        base = rlbench.PROTOCOL["base_tasks"]
        empty = {"task_order": [], "tasks": {}}
        for task in base:
            check_next_task(empty, task)
        with self.assertRaises(ValueError):
            check_next_task(empty, "reach_target")
        for order, seq in rlbench.PROTOCOL["task_orders"].items():
            for i in range(len(seq) + 1):
                previous = base + seq[:i]
                check_rlbench_tasks(previous, order=order, session=i)
                if i < len(seq):
                    check_next_task({"task_order": previous, "tasks": dict.fromkeys(previous)}, seq[i])
        with self.assertRaises(ValueError):
            check_rlbench_tasks(base + ["turn_oven_on"])
        with self.assertRaises(ValueError):
            check_rlbench_tasks(base + ["reach_target", "reach_target"])

    def test_r2_method_uses_checkpoint_metadata_and_shared_base(self):
        self.assertEqual(resolve_r2_method(None, None), "topic")
        for method in ("topic", "tsp"):
            self.assertEqual(resolve_r2_method(method, None), method)
            self.assertEqual(resolve_r2_method(None, method), method)
            self.assertEqual(resolve_r2_method(method, method), method)
        with self.assertRaises(ValueError):
            resolve_r2_method("topic", "tsp")
        with self.assertRaises(ValueError):
            resolve_r2_method("tsp", "topic")

    def test_all_seen_tasks_and_dataset_splits_across_two_seeds(self):
        self.check_stream("topic", "session")

    def test_tsp_stream_keeps_task_heads(self):
        self.check_stream("tsp", "task")

    def test_standard_base_skips_prompt_routing_only_at_s0(self):
        self.check_stream("topic", "session", base_variant="standard")

    def test_sam_e_stream_uses_no_task_library(self):
        self.check_stream("sam_e", "session", base_variant="standard")

    def check_stream(self, method, head_mode, base_variant="prompt"):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            order = rlbench.PROTOCOL["task_orders"]["B"]
            base = rlbench.PROTOCOL["base_tasks"]
            sessions = []
            for index, task in enumerate([None] + order):
                state = root / f"S{index}.pth"
                library = root / f"library{index}.pth"
                state.touch()
                if method != "sam_e":
                    write_library(library, root / "S0.pth", base + order[:index])
                sessions.append({"task": task, "checkpoint": str(state),
                                 "library": None if method == "sam_e" else str(library)})
            manifest = root / "stream.json"
            manifest.write_text(json.dumps({
                "order": "B", "method": method, "base_variant": base_variant, "sessions": sessions,
            }))
            seeds = [crc32(label.encode()) for label in ("first", "second")]
            calls = []
            actual_invoke = rlbench.invoke

            def invoke(script, args):
                if script != "eval_r2.py":
                    return actual_invoke(script, args)
                flags = dict(zip(args[::2], args[1::2]))
                task, seed = flags["--tasks"], flags["--seed"]
                target = flags["--output-json"]
                session = int(target.parents[1].name[1:])
                self.assertIn(task, base + order[:session])
                if method == "sam_e" or (session == 0 and base_variant == "standard"):
                    self.assertEqual(flags["--variant"], "standard")
                    for flag in ("--task-library", "--method"):
                        self.assertNotIn(flag, flags)
                else:
                    self.assertEqual(flags["--variant"], "r2")
                    self.assertEqual(flags["--method"], method)
                    self.assertEqual(flags["--task-library"], str(root / f"library{session}.pth"))
                self.assertEqual(flags["--model-path"], str(root / f"S{session}.pth"))
                self.assertEqual(flags["--eval-datafolder"], root / ("base" if task in base else "incremental"))
                self.assertEqual(flags["--eval-episodes"], 25)
                calls.append((seed, session, task))
                target.parent.mkdir(parents=True)
                score = (0.1 + session / 10) * seeds.index(seed)
                target.write_text(json.dumps({"success": {task: score}}))

            argv = ["rlbench.py", "evaluate", "--stream", str(manifest), "--config", str(root),
                    "--base-test", str(root / "base"), "--incremental-test", str(root / "incremental"),
                    "--seeds", *map(str, seeds), "--output", str(root / "evaluation")]
            with mock.patch("sys.argv", argv), mock.patch.object(rlbench, "invoke", side_effect=invoke):
                rlbench.main()
            expected = {(seed, i, task) for seed in seeds for i in range(6) for task in base + order[:i]}
            self.assertEqual(set(calls), expected)
            self.assertEqual(len(calls), 150)
            result = json.loads((root / "evaluation/summary.json").read_text())
            self.assertEqual(result["seeds"], seeds)
            self.assertEqual(result["method"], method)
            self.assertEqual(result["action_head_mode"], head_mode)
            self.assertEqual(result["routing_key"], None if method == "sam_e" else "prompt")
            self.assertAlmostEqual(result["average_success"]["mean"], 0.175)
            self.assertAlmostEqual(result["average_success"]["sample_sd"], 0.35 / 2**0.5)
            self.assertAlmostEqual(result["average_success"]["population_sd"], 0.175)
            self.assertLess(result["signed_nbt"]["mean"], 0.0)
