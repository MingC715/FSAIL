import unittest

from topic.summarize_continual import summarize, validate


class SummarizeContinualTest(unittest.TestCase):
    def setUp(self):
        self.payload = {
            "base_tasks": ["a", "b"],
            "sessions": [
                {
                    "session": 0,
                    "learned_task": None,
                    "success": {"a": 0.8, "b": 0.6},
                },
                {
                    "session": 1,
                    "learned_task": "c",
                    "success": {"a": 0.7, "b": 0.6, "c": 0.5},
                },
                {
                    "session": 2,
                    "learned_task": "d",
                    "success": {"a": 0.6, "b": 0.7, "c": 0.4, "d": 0.3},
                },
            ],
            "scratch_success": {"c": 0.3, "d": 0.2},
        }

    def test_summary(self):
        result = summarize(self.payload)
        self.assertEqual(result["n_tasks_final"], 4)
        self.assertAlmostEqual(result["initial_base_success"], 0.7)
        self.assertAlmostEqual(result["final_base_success"], 0.65)
        self.assertAlmostEqual(result["forward_transfer"], 0.15)
        self.assertGreater(result["negative_backward_transfer"], 0.0)
        self.assertLess(result["final_backward_transfer"], 0.0)

    def test_rejects_incomplete_session(self):
        del self.payload["sessions"][2]["success"]["a"]
        with self.assertRaisesRegex(ValueError, "task mismatch"):
            validate(self.payload)

    def test_rejects_percentages(self):
        self.payload["sessions"][0]["success"]["a"] = 80
        with self.assertRaisesRegex(ValueError, "outside"):
            validate(self.payload)


if __name__ == "__main__":
    unittest.main()
