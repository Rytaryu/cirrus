"""Offline tests for health_check: the workflow and missed-question checks."""

from __future__ import annotations

import sys
import unittest
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace as Thing

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import health_check  # noqa: E402

NOW = datetime(2026, 12, 15, 12, 0, tzinfo=timezone.utc)


def run(created: str, status: str = "completed", conclusion: str | None = "success") -> dict:
    return {
        "created_at": created,
        "status": status,
        "conclusion": conclusion,
        "html_url": f"https://github.com/x/runs/{created}",
    }


def outcome(question_id: int, forecasted: bool, resolution: str = "yes") -> Thing:
    return Thing(
        question_id=question_id,
        title=f"Q{question_id}",
        url=f"https://www.metaculus.com/questions/{question_id}/",
        resolution=resolution,
        forecasted=forecasted,
    )


class ChainTests(unittest.TestCase):
    def test_a_running_chain_is_healthy(self) -> None:
        problems, facts = health_check.check_chain(
            [run("2026-12-15T09:00:00Z", status="in_progress", conclusion=None)], NOW
        )
        self.assertEqual(problems, [])
        self.assertIn("going now", facts[0])

    def test_a_chain_with_no_recent_run_has_stopped(self) -> None:
        problems, _ = health_check.check_chain([run("2026-12-15T01:00:00Z")], NOW)
        self.assertEqual(len(problems), 1)
        self.assertIn("stopped", problems[0])

    def test_failures_in_the_last_day_are_reported_and_older_ones_are_not(self) -> None:
        runs = [
            run("2026-12-15T10:00:00Z", status="in_progress", conclusion=None),
            run("2026-12-15T05:00:00Z", conclusion="failure"),
            run("2026-12-13T05:00:00Z", conclusion="failure"),
        ]
        problems, _ = health_check.check_chain(runs, NOW)
        self.assertEqual(len(problems), 1)
        self.assertIn("1 forecasting run", problems[0])

    def test_no_runs_at_all_is_a_problem(self) -> None:
        problems, _ = health_check.check_chain([], NOW)
        self.assertEqual(len(problems), 1)


class MissedTests(unittest.TestCase):
    def test_unanswered_resolved_questions_are_problems(self) -> None:
        problems, facts = health_check.check_missed(
            [outcome(1, True), outcome(2, False), outcome(3, False, resolution="annulled")]
        )
        self.assertEqual(len(problems), 1)
        self.assertIn("1 resolved tournament question", problems[0])
        self.assertIn("forecast 1 of them", facts[0])

    def test_everything_answered_is_healthy(self) -> None:
        problems, _ = health_check.check_missed([outcome(1, True)])
        self.assertEqual(problems, [])

    def test_report_names_the_verdict(self) -> None:
        self.assertIn("Needs attention", health_check.render(["x"], [], NOW))
        self.assertIn("Healthy", health_check.render([], ["y"], NOW))


if __name__ == "__main__":
    unittest.main()
