"""Weekly calibration of cirrus's submitted probabilities.

The bot's aggregate can be systematically too confident or too timid. One
number per question type fixes that: the aggregate's log-odds (binary) or
log-probabilities (multiple choice) are multiplied by ``scale`` before the
forecast is submitted. A scale below 1 pulls forecasts toward even odds, above
1 pushes them away. Continuous questions are left alone.

calibration.json holds the scales in use. calibrate.py fits new ones every
Monday from resolved questions only, and changes the file only when the new
scale beats the current one out of sample by at least one standard error.

Between two forecasts of ours on the same question, the difference in peer
score is 100 * (ln p_new - ln p_old) for the probability given to what
happened, whatever the other forecasters did. So every comparison here is in
the same points the leaderboard adds up.
"""

from __future__ import annotations

import json
import math
import statistics
from pathlib import Path
from typing import Any

CALIBRATION_FILE = Path(__file__).resolve().parent / "calibration.json"
TYPES = ("binary", "multiple_choice")
MIN_PROBABILITY = 0.001
SCALE_GRID = [round(0.5 + 0.05 * step, 2) for step in range(23)]  # 0.5 .. 1.6
MAX_STEP = 0.2  # a scale moves at most this much in one week
MIN_QUESTIONS = 20
WATCH_QUESTIONS = 30
DEFAULT = {
    "version": 0,
    "binary": {"scale": 1.0},
    "multiple_choice": {"scale": 1.0},
}


# =============================================================================
# APPLYING
# =============================================================================


def load(path: Path = CALIBRATION_FILE) -> dict:
    """The calibration in use, or no change at all if the file is missing or broken."""
    try:
        data = json.loads(path.read_text())
    except (OSError, ValueError):
        return json.loads(json.dumps(DEFAULT))
    for kind in TYPES:
        scale = (data.get(kind) or {}).get("scale")
        if not isinstance(scale, (int, float)) or not 0.3 <= scale <= 2.0:
            data[kind] = {"scale": 1.0}
    return data


def _clamp(probability: float) -> float:
    return min(max(probability, MIN_PROBABILITY), 1 - MIN_PROBABILITY)


def scale_binary(probability: float, scale: float) -> float:
    """Multiply the log-odds by ``scale``."""
    p = _clamp(probability)
    log_odds = math.log(p / (1 - p)) * scale
    return _clamp(1 / (1 + math.exp(-log_odds)))


def scale_options(probabilities: dict[str, float], scale: float) -> dict[str, float]:
    """Raise every probability to ``scale`` and renormalize (a temperature)."""
    if not probabilities:
        return probabilities
    powered = {name: _clamp(p) ** scale for name, p in probabilities.items()}
    total = sum(powered.values())
    scaled = {name: value / total for name, value in powered.items()}
    # Keep every option above the floor Metaculus accepts, then renormalize.
    floored = {name: max(value, MIN_PROBABILITY) for name, value in scaled.items()}
    total = sum(floored.values())
    return {name: value / total for name, value in floored.items()}


def apply(prediction: Any, kind: str | None, calibration: dict) -> Any:
    """A recorded-style prediction (float or option table) after calibration."""
    scale = (calibration.get(kind) or {}).get("scale", 1.0) if kind in TYPES else 1.0
    if scale == 1.0:
        return prediction
    if kind == "binary" and isinstance(prediction, (int, float)):
        return scale_binary(float(prediction), scale)
    if kind == "multiple_choice" and isinstance(prediction, dict):
        return scale_options(prediction, scale)
    return prediction


# =============================================================================
# FITTING (resolved questions only)
# =============================================================================


def probability_of_outcome(prediction: Any, resolution: str | None, kind: str | None) -> float | None:
    """The probability a forecast gave to what happened, or None if it can't be read."""
    if kind == "binary" and isinstance(prediction, (int, float)) and resolution in ("yes", "no"):
        return prediction if resolution == "yes" else 1 - prediction
    if kind == "multiple_choice" and isinstance(prediction, dict) and resolution in prediction:
        return prediction[resolution]
    return None


def points(prediction: Any, resolution: str, kind: str, scale: float) -> float | None:
    """100 * ln(probability of the outcome) after scaling: peer-score points up to a constant."""
    p = probability_of_outcome(apply(prediction, kind, {kind: {"scale": scale}}), resolution, kind)
    return None if p is None else 100 * math.log(_clamp(p))


def best_scale(items: list[dict], kind: str) -> float:
    """The grid scale with the highest total points on these questions."""
    def total(scale: float) -> float:
        return sum(points(item["raw"], item["resolution"], kind, scale) or 0.0 for item in items)
    return max(SCALE_GRID, key=lambda scale: (total(scale), -abs(scale - 1.0)))


def _paired(differences: list[float]) -> dict:
    spread = statistics.stdev(differences) if len(differences) > 1 else 0.0
    return {
        "questions": len(differences),
        "mean": round(statistics.fmean(differences), 2) if differences else 0.0,
        "standard_error": round(spread / math.sqrt(len(differences)), 2) if differences else 0.0,
    }


def cross_fitted_gain(items: list[dict], kind: str, current: float) -> dict:
    """
    How much fitting a scale gains on questions the fit did not see.

    The questions are split in time into an older and a newer half. A scale is
    fitted on each half and scored on the other, so every question is scored
    out of sample. The gain per question is the points of that out-of-sample
    scale minus the points of the current scale.
    """
    ordered = sorted(items, key=lambda item: item["time"])
    middle = len(ordered) // 2
    halves = [ordered[:middle], ordered[middle:]]
    differences = []
    for fit_on, score_on in ((halves[0], halves[1]), (halves[1], halves[0])):
        if not fit_on:
            continue
        scale = best_scale(fit_on, kind)
        for item in score_on:
            new = points(item["raw"], item["resolution"], kind, scale)
            old = points(item["raw"], item["resolution"], kind, current)
            if new is not None and old is not None:
                differences.append(new - old)
    return _paired(differences)


def decide(items: list[dict], calibration: dict) -> tuple[dict, list[str]]:
    """
    The calibration for next week and a plain account of why.

    :param items: resolved questions with ``kind``, ``raw`` (the aggregate
        before calibration), ``resolution``, ``time`` and, when the forecast was
        made with a calibration, ``calibration_version``
    :param calibration: the calibration in use
    """
    new = json.loads(json.dumps(calibration))
    notes: list[str] = []
    changed = False
    for kind in TYPES:
        current = calibration[kind]["scale"]
        mine = [
            item
            for item in items
            if item["kind"] == kind
            and probability_of_outcome(item["raw"], item["resolution"], kind) is not None
        ]
        status, scale = _check_watch(mine, calibration, kind, notes)
        if status == "revert":
            new[kind] = {"scale": scale}
            changed = True
            continue
        if status == "watching":
            continue
        if status == "passed":
            new[kind] = {"scale": current}  # stop watching; the scale stays
        if len(mine) < MIN_QUESTIONS:
            notes.append(f"{kind}: {len(mine)} resolved questions, need {MIN_QUESTIONS}; kept {current}.")
            continue
        gain = cross_fitted_gain(mine, kind, current)
        target = best_scale(mine, kind)
        step = max(-MAX_STEP, min(MAX_STEP, target - current))
        proposed = round(current + step, 2)
        summary = (
            f"{kind}: {gain['questions']} questions, best fit {target}, out-of-sample gain "
            f"{gain['mean']} points per question (standard error {gain['standard_error']})"
        )
        if (
            proposed != current
            and gain["questions"] >= MIN_QUESTIONS
            and gain["mean"] > 0
            and gain["mean"] >= gain["standard_error"]
        ):
            new[kind] = {"scale": proposed, "previous": current}
            changed = True
            notes.append(f"{summary}; changed {current} -> {proposed}.")
        else:
            notes.append(f"{summary}; kept {current}.")
    if changed:
        new["version"] = int(calibration.get("version", 0)) + 1
    return new, notes


def _check_watch(
    items: list[dict], calibration: dict, kind: str, notes: list[str]
) -> tuple[str | None, float | None]:
    """
    After a change, watch the next questions and undo it if it does worse.

    :return: ("revert", the scale to go back to), ("watching", None) while
        fewer than WATCH_QUESTIONS have resolved, ("passed", None) once the
        change has held up, or (None, None) when nothing is being watched
    """
    previous = (calibration.get(kind) or {}).get("previous")
    if previous is None:
        return None, None
    current = calibration[kind]["scale"]
    since = [
        item for item in items
        if item.get("calibration_version") == calibration.get("version")
    ]
    if len(since) < WATCH_QUESTIONS:
        notes.append(
            f"{kind}: watching the change from {previous} to {current}: {len(since)} of "
            f"{WATCH_QUESTIONS} questions resolved so far; no other change until then."
        )
        return "watching", None
    differences = [
        points(item["raw"], item["resolution"], kind, current)
        - points(item["raw"], item["resolution"], kind, previous)
        for item in since
    ]
    result = _paired(differences)
    if result["mean"] < 0 and -result["mean"] >= result["standard_error"]:
        notes.append(
            f"{kind}: the change to {current} lost {-result['mean']} points per question over "
            f"{result['questions']} questions (standard error {result['standard_error']}); "
            f"went back to {previous}."
        )
        return "revert", previous
    notes.append(
        f"{kind}: the change to {current} held up over {result['questions']} questions "
        f"({result['mean']} points per question against {previous})."
    )
    return "passed", None


def save(calibration: dict, path: Path = CALIBRATION_FILE) -> None:
    path.write_text(json.dumps(calibration, indent=2) + "\n")
