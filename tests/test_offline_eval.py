"""Offline tests for offline_eval: research extraction, scoring and the rule."""

from __future__ import annotations

import json
import math
import sys
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import offline_eval  # noqa: E402

COMMENT = """# SUMMARY
*Question*: Will it happen?

# RESEARCH
## Report 1 Research
Two research assistants searched the web.
### Research report from the claude lane
Fact one (2026-11-10).

# FORECASTS
## R1: Forecaster 1 Reasoning
Probability: 30%
"""


def case(question_id: int, kind: str, difference: float) -> dict:
    return {"question_id": question_id, "kind": kind, "difference": difference}


class HelperTests(unittest.TestCase):
    def test_research_is_read_back_from_a_comment(self) -> None:
        research = offline_eval.extract_research(COMMENT)
        self.assertTrue(research.startswith("Two research assistants"))
        self.assertIn("Fact one", research)
        self.assertNotIn("Probability", research)
        self.assertIsNone(offline_eval.extract_research("no research here"))

    def test_metaculus_lines_are_removed(self) -> None:
        text = "A poll says 40%.\nMetaculus community: 62%.\nSee metaculus.com/questions/1"
        self.assertEqual(offline_eval.strip_metaculus(text), "A poll says 40%.")

    def test_points_are_log_probability_of_the_outcome(self) -> None:
        self.assertAlmostEqual(offline_eval.points(0.8, "no", "binary"), 100 * math.log(0.2))
        self.assertAlmostEqual(
            offline_eval.points({"a": 0.6, "b": 0.4}, "a", "multiple_choice"), 100 * math.log(0.6)
        )
        self.assertIsNone(offline_eval.points(0.8, "annulled", "binary"))

    def test_expected_points_peak_at_the_community_prediction(self) -> None:
        at = offline_eval.expected_points(0.3, 0.3)
        self.assertGreater(at, offline_eval.expected_points(0.5, 0.3))
        self.assertGreater(at, offline_eval.expected_points(0.1, 0.3))
        self.assertAlmostEqual(offline_eval.expected_points(0.5, 1.0), 100 * math.log(0.5))

    def test_the_clock_is_frozen_for_the_prompts(self) -> None:
        import main
        import pendulum

        moment = datetime(2026, 11, 20, 12, 0, tzinfo=timezone.utc)
        patches = offline_eval.frozen_clock(moment)
        for patch in patches:
            patch.start()
        try:
            self.assertEqual(main.datetime.now().strftime("%Y-%m-%d"), "2026-11-20")
            self.assertEqual(pendulum.now(tz="UTC").strftime("%Y-%m-%d"), "2026-11-20")
            self.assertEqual(main.datetime.now(timezone.utc), moment)
        finally:
            for patch in patches:
                patch.stop()
        self.assertNotEqual(main.datetime.now().strftime("%Y-%m-%d"), "2026-11-20")


class RuleTests(unittest.TestCase):
    def test_a_clear_gain_passes(self) -> None:
        cases = [case(i, "binary", 3.0 + (i % 3)) for i in range(25)]
        result = offline_eval.judge(cases)
        self.assertTrue(result["passes"])
        self.assertIn("Better", result["verdict"])

    def test_too_few_questions_never_pass(self) -> None:
        result = offline_eval.judge([case(i, "binary", 5.0 + i % 2) for i in range(10)])
        self.assertFalse(result["passes"])
        self.assertIn("Not enough", result["verdict"])

    def test_a_type_that_gets_worse_blocks_adoption(self) -> None:
        cases = [case(i, "binary", 8.0 + (i % 3)) for i in range(25)]
        cases += [case(100 + i, "multiple_choice", -6.0 - (i % 2)) for i in range(10)]
        result = offline_eval.judge(cases)
        self.assertFalse(result["passes"])
        self.assertIn("multiple_choice", result["verdict"])

    def test_noise_is_not_a_gain(self) -> None:
        cases = [case(i, "binary", (-1) ** i * 10.0) for i in range(30)]
        self.assertFalse(offline_eval.judge(cases)["passes"])


class CompareTests(unittest.TestCase):
    def test_files_are_compared_on_shared_questions(self) -> None:
        first = {"mode": "screen", "cost": 1.0, "cases": [
            {"question_id": 1, "kind": "binary", "points": -60.0},
            {"question_id": 2, "kind": "binary", "points": -50.0},
            {"question_id": 3, "kind": "binary", "error": "x"},
        ]}
        second = {"mode": "screen", "cost": 0.2, "cases": [
            {"question_id": 1, "kind": "binary", "points": -55.0},
            {"question_id": 3, "kind": "binary", "points": -40.0},
        ]}
        cases = offline_eval.compare_files(first, second)
        self.assertEqual([(c["question_id"], c["difference"]) for c in cases], [(1, 5.0)])
        with tempfile.TemporaryDirectory() as folder:
            a, b = Path(folder) / "a.json", Path(folder) / "b.json"
            a.write_text(json.dumps(first))
            b.write_text(json.dumps(second))
            summary = Path(folder) / "out.md"
            self.assertEqual(offline_eval.main(["compare", str(a), str(b), "--summary", str(summary)]), 0)
            text = summary.read_text()
        self.assertIn("Not enough questions", text)
        self.assertIn("never adopt", text)


if __name__ == "__main__":
    unittest.main()
