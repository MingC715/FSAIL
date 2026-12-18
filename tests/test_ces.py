import unittest
from zlib import crc32

import torch

from topic.ces import build_similarity_edges, cosine_similarities, mix_action_heads


KEY = "mvt1.feat_fc.0.weight"


class CESTest(unittest.TestCase):
    def test_cosine(self):
        got = cosine_similarities(
            torch.tensor([1.0, 0.0]),
            {"same": torch.tensor([2.0, 0.0]), "orth": torch.tensor([0.0, 1.0])},
        )
        self.assertAlmostEqual(got["same"], 1.0)
        self.assertAlmostEqual(got["orth"], 0.0)

    def test_paper_equation(self):
        current = {KEY: torch.tensor([10.0])}
        base = {KEY: torch.tensor([2.0])}
        previous = {
            "a": {KEY: torch.tensor([4.0])},
            "b": {KEY: torch.tensor([8.0])},
        }
        mixed, metadata = mix_action_heads(
            current_state=current,
            base_state=base,
            previous_states=previous,
            similarities={"a": 0.5, "b": 1.0},
            action_head_keys=[KEY],
        )
        # 0.2 * (10 + mean(0.5*4, 1.0*8)) + 0.8 * 2 = 4.6
        self.assertAlmostEqual(float(mixed[KEY]), 4.6, places=6)
        self.assertEqual(metadata["selected_tasks"], ["a", "b"])

    def test_shuffled_edges_use_the_provided_seed(self):
        scores = {"a": 0.2, "b": 0.8, "c": 0.4}
        options = dict(top_k=None, intervention="shuffled_edges")
        with self.assertRaisesRegex(ValueError, "seed"):
            build_similarity_edges(scores, **options)
        options["seed"] = crc32(self.id().encode())
        first = build_similarity_edges(scores, **options)
        self.assertEqual(first, build_similarity_edges(scores, **options))
        self.assertCountEqual([e["source_task"] for e in first], scores.keys())

    def test_drop_top_edge(self):
        got = build_similarity_edges({"a": 0.2, "b": 0.8}, top_k=2, intervention="drop_top_edge")
        self.assertEqual(got, [{"edge_task": "a", "source_task": "a", "weight": 0.2}])

    def test_replace_top_edge_uses_bottom_head_with_top_weight(self):
        got = build_similarity_edges(
            {"a": 0.2, "b": 0.8},
            top_k=1,
            intervention="replace_top_with_bottom_edge",
        )
        self.assertEqual(got, [{"edge_task": "b", "source_task": "a", "weight": 0.8}])


if __name__ == "__main__":
    unittest.main()
