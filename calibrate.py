"""Fit next week's calibration from resolved questions and update calibration.json.

    uv run --group integrations python calibrate.py --summary calibration.md          # dry run
    uv run --group integrations python calibrate.py --apply --summary calibration.md  # write the file

Runs every Monday from calibrate.yaml. A scale changes only when, on questions
the fit did not see, it beats the current scale by at least one standard error
of the per-question gain, over at least 20 resolved questions; it moves at
most 0.2 in one week. After a change the next 30 questions are watched, and
the change is undone if it does worse. See calibration.py.

Only resolved questions are read. Nothing here forecasts or spends API credits.
"""

from __future__ import annotations

import argparse
import sys

import calibration
from lane_review import enable_proxy_auth, fetch_rows, uses_proxy_auth

DEFAULT_DAYS = 180


def items_from_rows(rows: list[dict]) -> list[dict]:
    """The resolved binary and multiple choice questions calibration can learn from."""
    return [
        {
            "kind": row["type"],
            "raw": row.get("final_raw"),
            "resolution": row["resolution"],
            "time": row.get("time") or "",
            "calibration_version": row.get("calibration_version"),
        }
        for row in rows
        if row.get("type") in calibration.TYPES and row.get("final_raw") is not None
    ]


def render(old: dict, new: dict, notes: list[str], applied: bool) -> str:
    changed = any(old[kind]["scale"] != new[kind]["scale"] for kind in calibration.TYPES)
    if not changed:
        verdict = "No change this week"
    elif applied:
        verdict = "Calibration changed"
    else:
        verdict = "Calibration would change (dry run)"
    lines = [f"# cirrus calibration: {verdict}", ""]
    for kind in calibration.TYPES:
        lines.append(f"- {kind}: scale {old[kind]['scale']} -> {new[kind]['scale']}")
    lines += ["", "## Why", ""] + [f"- {note}" for note in notes]
    return "\n".join(lines) + "\n"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Update cirrus's weekly calibration")
    parser.add_argument("--resolved-since", type=int, default=DEFAULT_DAYS, metavar="DAYS")
    parser.add_argument("--apply", action="store_true", help="write calibration.json")
    parser.add_argument("--summary", help="write the markdown report to this file")
    parser.add_argument("--max-comments", type=int, default=3000)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if uses_proxy_auth():
        enable_proxy_auth()
    old = calibration.load()
    rows = fetch_rows(args.resolved_since, args.max_comments, 0.7)
    new, notes = calibration.decide(items_from_rows(rows), old)
    if args.apply and new != old:
        calibration.save(new)
    report = render(old, new, notes, args.apply)
    print(report)
    if args.summary:
        with open(args.summary, "w") as file:
            file.write(report)
    return 0


if __name__ == "__main__":
    sys.exit(main())
