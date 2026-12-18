import tempfile
import unittest
from pathlib import Path
from zlib import crc32

import torch

from samE.utils.graph import graph_action_head, resume_graph
from topic.ces import DEFAULT_ACTION_HEAD_KEYS
from topic.task_library import (
    add_task, check_policy_library, load_library, new_library, route_queries, save_library,
)


def state(value):
    return {key: torch.tensor([float(value)]) for key in DEFAULT_ACTION_HEAD_KEYS}


class TaskLibraryTest(unittest.TestCase):
    def test_round_trip_and_routing(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            base_checkpoint = root / "base.pth"
            base_checkpoint.write_bytes(b"base")
            library = new_library(
                implementation_version="test",
                base_checkpoint=base_checkpoint,
                base_state=state(1),
            )
            for index, (task, prototype) in enumerate((("left", [1.0, 0.0]), ("right", [0.0, 1.0]))):
                checkpoint = root / f"{task}.pth"
                checkpoint.write_bytes(task.encode())
                add_task(
                    library,
                    task=task,
                    session=index,
                    learned_prompt=torch.full((5, 2), float(index)),
                    ces_representation=torch.tensor(prototype),
                    raw_state=state(index + 2),
                    source_checkpoint=checkpoint,
                    training_metadata={"seed": crc32(task.encode())},
                )
            path = root / "library.pth"
            save_library(library, path)
            loaded = load_library(path)
            tasks, similarities = route_queries(torch.tensor([[0.9, 0.1], [0.1, 0.9]]), loaded)
            self.assertEqual(tasks, ["left", "right"])
            torch.testing.assert_close(similarities.argmax(dim=1), torch.arange(2))
            self.assertEqual(tuple(similarities.shape), (2, 2))
            self.assertEqual(
                float(loaded["tasks"]["left"]["raw_action_head"][DEFAULT_ACTION_HEAD_KEYS[0]]),
                2.0,
            )

    def test_policy_and_library_must_share_the_base_or_session(self):
        library = {"base_checkpoint": {"sha256": "base"}}

        def check(policy, expected):
            check_policy_library(
                library,
                policy_sha256=policy,
                expected_library_sha256=expected,
                library_sha256="current",
            )

        check("base", None)
        check("increment", "current")
        with self.assertRaisesRegex(ValueError, "different base"):
            check("other", None)
        with self.assertRaisesRegex(ValueError, "different sessions"):
            check("increment", "previous")

    def test_rejected_task_does_not_change_the_library(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "model.pth"
            source.write_bytes(b"fixture")
            library = new_library(
                implementation_version="test", base_checkpoint=source, base_state=state(0)
            )
            broken = state(1)
            broken[DEFAULT_ACTION_HEAD_KEYS[-1]].fill_(float("nan"))
            for head, size in ((broken, 2), (state(2), 3)):
                with self.subTest(size=size), self.assertRaises(ValueError):
                    add_task(
                        library,
                        task="new",
                        session=0,
                        learned_prompt=torch.ones(5, 2),
                        ces_representation=torch.ones(size),
                        raw_state=head,
                        source_checkpoint=source,
                        training_metadata={},
                    )
                self.assertEqual(library["task_order"], [])
                self.assertEqual(library["tasks"], {})

    def test_graph_mixing_uses_all_pre_fusion_heads(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            previous = root / "previous"
            previous.mkdir()
            torch.save({"model_state": state(5)}, previous / "base.pth")
            for index, value in enumerate((10, 4, 7)):
                torch.save(
                    {"model_state": state(99), "raw_action_head": state(value)},
                    previous / f"model_{index}.pth",
                )
            graph = {name: torch.tensor([1.0, 0.0]) for name in ("a", "b", "c", "current")}
            mixed = graph_action_head(
                state(2), graph, root, previous_directory=previous, base_checkpoint=previous / "base.pth"
            )
            torch.testing.assert_close(mixed, state(0.2 * (2 + (10 + 4 + 7) / 3) + 0.8 * 5))

    def test_graph_with_no_prior_tasks_has_zero_relation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            torch.save({"model_state": state(5)}, root / "base.pth")
            graph = {"current": torch.tensor([1.0, 0.0])}
            mixed = graph_action_head(state(2), graph, root, base_checkpoint=root / "base.pth")
            torch.testing.assert_close(mixed, state(0.2 * 2 + 0.8 * 5))

    def test_resume_keeps_prior_tasks_and_rejects_different_orders(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            graph = {"base": torch.ones(2)}
            tasks = ["first", "second"]
            self.assertEqual(resume_graph(graph, tasks, root, 1), 0)
            stored = {**graph, "first": torch.zeros(2)}
            torch.save({"epoch": 1, "graph": stored}, root / "model_last.pth")
            with self.assertRaises(ValueError):
                resume_graph(graph, list(reversed(tasks)), root, 1)
            self.assertEqual(list(graph), ["base"])
            self.assertEqual(resume_graph(graph, tasks, root, 1), 1)
            torch.testing.assert_close(graph, stored)


if __name__ == "__main__":
    unittest.main()
