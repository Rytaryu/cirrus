"""Offline tests for the weekly calibration: applying, fitting and deciding."""

from __future__ import annotations

import json
import math
import random
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import calibrate  # noqa: E402
import calibration  # noqa: E402

NEUTRAL = {"version": 0, "binary": {"scale": 1.0}, "multiple_choice": {"scale": 1.0}}


def overconfident(count: int, seed: int = 1) -> list[dict]:
    """Binary questions where the bot says 90% / 10% but is right only 70% of the time."""
    rng = random.Random(seed)
    items = []
    for index in range(count):
        says_yes = index % 2 == 0
        right = rng.random() < 0.7
        happened = says_yes if right else not says_yes
        items.append({
            "kind": "binary",
            "raw": 0.9 if says_yes else 0.1,
            "resolution": "yes" if happened else "no",
            "time": f"2026-11-{1 + index // 10:02d}T{index % 10:02d}:00:00Z",
            "calibration_version": None,
        })
    return items


class ApplyTests(unittest.TestCase):
    def test_binary_scale_moves_log_odds(self) -> None:
        self.assertAlmostEqual(calibration.scale_binary(0.5, 0.5), 0.5)
        self.assertAlmostEqual(calibration.scale_binary(0.8, 1.0), 0.8)
        self.assertLess(calibration.scale_binary(0.9, 0.5), 0.9)
        self.assertGreater(calibration.scale_binary(0.9, 1.5), 0.9)
        self.assertGreaterEqual(calibration.scale_binary(0.0, 2.0), 0.001)

    def test_option_scale_keeps_a_valid_table(self) -> None:
        table = calibration.scale_options({"a": 0.7, "b": 0.2, "c": 0.1}, 0.5)
        self.assertAlmostEqual(sum(table.values()), 1.0)
        self.assertLess(table["a"], 0.7)
        self.assertGreater(table["c"], 0.1)

    def test_missing_or_broken_file_changes_nothing(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "calibration.json"
            self.assertEqual(calibration.load(path), NEUTRAL)
            path.write_text(json.dumps({"version": 2, "binary": {"scale": 9}}))
            loaded = calibration.load(path)
            self.assertEqual(loaded["binary"]["scale"], 1.0)
            self.assertEqual(loaded["multiple_choice"]["scale"], 1.0)

    def test_the_file_in_the_repository_is_valid(self) -> None:
        loaded = calibration.load()
        for kind in calibration.TYPES:
            self.assertIn("scale", loaded[kind])


class DecideTests(unittest.TestCase):
    def test_an_overconfident_bot_is_pulled_in_by_at_most_one_step(self) -> None:
        new, notes = calibration.decide(overconfident(200), NEUTRAL)
        self.assertEqual(new["binary"]["scale"], 0.8)
        self.assertEqual(new["binary"]["previous"], 1.0)
        self.assertEqual(new["version"], 1)
        self.assertEqual(new["multiple_choice"]["scale"], 1.0)
        self.assertTrue(any("changed 1.0 -> 0.8" in note for note in notes))

    def test_too_few_questions_change_nothing(self) -> None:
        new, notes = calibration.decide(overconfident(10), NEUTRAL)
        self.assertEqual(new, NEUTRAL)
        self.assertIn("need 20", notes[0])

    def test_a_well_calibrated_bot_is_left_alone(self) -> None:
        rng = random.Random(3)
        items = []
        for index in range(300):
            p = rng.choice([0.1, 0.3, 0.5, 0.7, 0.9])
            items.append({
                "kind": "binary", "raw": p,
                "resolution": "yes" if rng.random() < p else "no",
                "time": f"t{index:04d}", "calibration_version": None,
            })
        new, _ = calibration.decide(items, NEUTRAL)
        self.assertEqual(new["binary"]["scale"], 1.0)

    def test_nothing_else_changes_while_a_change_is_watched(self) -> None:
        current = {"version": 1, "binary": {"scale": 0.8, "previous": 1.0},
                   "multiple_choice": {"scale": 1.0}}
        new, notes = calibration.decide(overconfident(200), current)
        self.assertEqual(new, current)
        self.assertTrue(any("0 of 30" in note for note in notes))

    def test_a_change_that_does_worse_is_undone(self) -> None:
        # The change pushed forecasts out, but the bot was already too confident.
        current = {"version": 1, "binary": {"scale": 1.2, "previous": 1.0},
                   "multiple_choice": {"scale": 1.0}}
        items = overconfident(60)
        for item in items:
            item["calibration_version"] = 1
        new, notes = calibration.decide(items, current)
        self.assertEqual(new["binary"], {"scale": 1.0})
        self.assertEqual(new["version"], 2)
        self.assertTrue(any("went back to 1.0" in note for note in notes))

    def test_a_change_that_holds_up_stops_being_watched(self) -> None:
        current = {"version": 1, "binary": {"scale": 0.8, "previous": 1.0},
                   "multiple_choice": {"scale": 1.0}}
        items = overconfident(60)
        for item in items:
            item["calibration_version"] = 1
        new, notes = calibration.decide(items, current)
        self.assertTrue(any("held up" in note for note in notes))
        # The bot is still too confident, so the next step is taken from 0.8.
        self.assertEqual(new["binary"], {"scale": 0.6, "previous": 0.8})


class ScriptTests(unittest.TestCase):
    def test_rows_become_items_with_the_raw_forecast(self) -> None:
        rows = [
            {"type": "binary", "final_raw": 0.4, "resolution": "yes", "time": "t1",
             "calibration_version": 2},
            {"type": "numeric", "final_raw": None, "resolution": "3", "time": "t2"},
            {"type": "binary", "final_raw": None, "resolution": "no", "time": "t3"},
        ]
        self.assertEqual(
            calibrate.items_from_rows(rows),
            [{"kind": "binary", "raw": 0.4, "resolution": "yes", "time": "t1",
              "calibration_version": 2}],
        )

    def test_report_says_whether_anything_changed(self) -> None:
        changed = {**NEUTRAL, "binary": {"scale": 0.8, "previous": 1.0}}
        self.assertIn("No change", calibrate.render(NEUTRAL, NEUTRAL, [], True))
        self.assertIn("Calibration changed", calibrate.render(NEUTRAL, changed, [], True))
        self.assertIn("dry run", calibrate.render(NEUTRAL, changed, [], False))


class PointsTests(unittest.TestCase):
    def test_points_are_log_probability_of_the_outcome(self) -> None:
        self.assertAlmostEqual(
            calibration.points(0.8, "yes", "binary", 1.0), 100 * math.log(0.8)
        )
        self.assertAlmostEqual(
            calibration.points({"a": 0.6, "b": 0.4}, "b", "multiple_choice", 1.0),
            100 * math.log(0.4),
        )


if __name__ == "__main__":
    unittest.main()
