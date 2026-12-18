import unittest

from topic.summarize_continual import summarize


class PaperMetricTests(unittest.TestCase):
    def test_signed_task_weighting_and_final_task_exclusion(self):
        stream = {
            "base_tasks": ["base"],
            "sessions": [
                {"session": 0, "learned_task": None, "success": {"base": 0.4}},
                {"session": 1, "learned_task": "first", "success": {"base": 0.6, "first": 0.5}},
                {
                    "session": 2,
                    "learned_task": "last",
                    "success": {"base": 0.8, "first": 0.4, "last": 1.0},
                },
            ],
        }
        result = summarize(stream)
        # base contributes (-0.2-0.4)/2; first contributes +0.1.
        self.assertAlmostEqual(result["negative_backward_transfer"], -0.1)
        self.assertEqual(set(result["per_task_mean_drop"]), {"base", "first"})
        self.assertAlmostEqual(result["average_success_over_sessions"], (0.4 + 0.55 + 2.2 / 3) / 3)

    def test_base_alone_has_no_backward_transfer(self):
        r = summarize(
            {
                "base_tasks": ["base"],
                "sessions": [{"session": 0, "learned_task": None, "success": {"base": 1.0}}],
            }
        )
        self.assertIsNone(r["negative_backward_transfer"])

    def test_missing_previous_task_fails(self):
        with self.assertRaises(ValueError):
            summarize(
                {
                    "base_tasks": ["base"],
                    "sessions": [
                        {"session": 0, "learned_task": None, "success": {"base": 0.4}},
                        {"session": 1, "learned_task": "first", "success": {"first": 1.0}},
                    ],
                }
            )
