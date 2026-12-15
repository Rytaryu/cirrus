"""
Compare the challenger bot with the main bot on resolved questions.

The challenger is cirrus's second Metaculus account, marked as a secondary bot.
It runs one candidate change (the `challenger` branch) on a fixed sample of
MiniBench questions that the main bot also forecasts (see run_challenger.yaml).
Once those questions resolve, this script pairs the two bots' official spot
peer scores question by question and applies the adoption rule from the design:

- the mean difference (challenger minus main) is at least one standard error
  above zero,
- no question type is clearly worse (its mean difference is not below minus
  its own standard error),
- at least 20 questions,
- after 60 questions without passing, the idea is dropped.

Only resolved questions are read. Tournament rules forbid looking at forecasts
on open tournament questions and changing the bot because of them, so nothing
here, and nothing in the workflow that runs it, lists open questions.

Both bots score against the same crowd, so the difference of their spot peer
scores is the difference of their log scores (scaled slightly when both are in
the crowd), the same quantity the leaderboard adds up.

Environment: METACULUS_TOKEN (main bot) and METACULUS_TOKEN_CHALLENGER.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import sys

MIN_QUESTIONS = 20
GIVE_UP_QUESTIONS = 60


def pair_rows(main_rows: list[dict], challenger_rows: list[dict]) -> list[dict]:
    """Questions both bots were scored on, with both spot peer scores."""
    main_by_question = {row["question_id"]: row for row in main_rows}
    pairs = []
    for row in challenger_rows:
        other = main_by_question.get(row["question_id"])
        if other is None:
            continue
        if row.get("spot_peer_score") is None or other.get("spot_peer_score") is None:
            continue
        pairs.append(
            {
                "question_id": row["question_id"],
                "post_id": row.get("post_id"),
                "title": row.get("title"),
                "url": row.get("url"),
                "type": row.get("type"),
                "challenger_commit": row.get("commit"),
                "main_commit": other.get("commit"),
                "challenger": row["spot_peer_score"],
                "main": other["spot_peer_score"],
                "difference": row["spot_peer_score"] - other["spot_peer_score"],
            }
        )
    return pairs


def _stats(differences: list[float]) -> dict:
    n = len(differences)
    mean = sum(differences) / n if n else None
    se = statistics.stdev(differences) / math.sqrt(n) if n > 1 else None
    return {"questions": n, "mean_difference": mean, "standard_error": se}


def judge(pairs: list[dict]) -> dict:
    """
    The verdict on one candidate.

    :return: overall stats, stats per question type, and verdict: "adopt",
        "drop" or "keep testing"
    """
    overall = _stats([pair["difference"] for pair in pairs])
    by_type: dict[str, list[float]] = {}
    for pair in pairs:
        by_type.setdefault(pair.get("type") or "unknown", []).append(pair["difference"])
    types = {name: _stats(values) for name, values in sorted(by_type.items())}
    worse = [
        name
        for name, entry in types.items()
        if entry["standard_error"] is not None
        and entry["mean_difference"] < -entry["standard_error"]
    ]
    n, mean, se = overall["questions"], overall["mean_difference"], overall["standard_error"]
    passes = (
        n >= MIN_QUESTIONS
        and se is not None
        and mean is not None
        and mean > 0
        and mean >= se
        and not worse
    )
    if passes:
        verdict = "adopt"
    elif n >= GIVE_UP_QUESTIONS:
        verdict = "drop"
    else:
        verdict = "keep testing"
    return {"overall": overall, "types": types, "worse_types": worse, "verdict": verdict}


def by_commit(pairs: list[dict]) -> dict[str, list[dict]]:
    groups: dict[str, list[dict]] = {}
    for pair in pairs:
        groups.setdefault(pair.get("challenger_commit") or "unknown", []).append(pair)
    return groups


def _show(value: float | None) -> str:
    return "–" if value is None else f"{value:+.2f}"


def render(pairs: list[dict], title: str) -> str:
    lines = [f"## Challenger vs main bot: {title}", ""]
    if not pairs:
        lines.append("No resolved question has a scored forecast from both bots yet.")
        return "\n".join(lines) + "\n"
    lines += [
        "Difference = challenger's spot peer score minus the main bot's, on the same question.",
        f"Adopt: mean ≥ 1 SE above zero, no type below −1 SE, at least {MIN_QUESTIONS} "
        f"questions. Drop after {GIVE_UP_QUESTIONS} questions without passing.",
        "",
        "| challenger commit | questions | mean difference | SE | worse types | verdict |",
        "|---|---|---|---|---|---|",
    ]
    for commit, group in by_commit(pairs).items():
        result = judge(group)
        overall = result["overall"]
        lines.append(
            f"| {commit} | {overall['questions']} | {_show(overall['mean_difference'])} | "
            f"{_show(overall['standard_error'])} | {', '.join(result['worse_types']) or '–'} | "
            f"{result['verdict']} |"
        )
    lines += ["", "### By question type (all commits)", "",
              "| type | questions | mean difference | SE |", "|---|---|---|---|"]
    for name, entry in judge(pairs)["types"].items():
        lines.append(
            f"| {name} | {entry['questions']} | {_show(entry['mean_difference'])} | "
            f"{_show(entry['standard_error'])} |"
        )
    return "\n".join(lines) + "\n"


def fetch(token_env: str, days: int, max_comments: int, seconds: float) -> list[dict]:
    """Resolved, scored questions of the account whose token is in `token_env`."""
    import lane_review

    token = os.getenv(token_env, "").strip()
    if not token:
        raise SystemExit(f"{token_env} is not set")
    saved = os.environ.get("METACULUS_TOKEN")
    os.environ["METACULUS_TOKEN"] = token
    try:
        return lane_review.fetch_rows(days, max_comments, seconds)
    finally:
        if saved is None:
            os.environ.pop("METACULUS_TOKEN", None)
        else:
            os.environ["METACULUS_TOKEN"] = saved


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--resolved-since", type=int, default=90, metavar="DAYS")
    parser.add_argument("--commits", default="",
                        help="only these challenger commits (comma separated)")
    parser.add_argument("--from-json", metavar="FILE", help="re-render pairs saved with --output")
    parser.add_argument("--output", help="write the pairs and verdicts to this json file")
    parser.add_argument("--summary", help="write the markdown report to this file")
    parser.add_argument("--max-comments", type=int, default=2000)
    parser.add_argument("--seconds-between-requests", type=float, default=0.7)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.from_json:
        with open(args.from_json) as file:
            pairs = json.load(file)["pairs"]
    else:
        main_rows = fetch("METACULUS_TOKEN", args.resolved_since, args.max_comments,
                          args.seconds_between_requests)
        challenger_rows = fetch("METACULUS_TOKEN_CHALLENGER", args.resolved_since,
                                args.max_comments, args.seconds_between_requests)
        pairs = pair_rows(main_rows, challenger_rows)
    commits = {commit.strip()[:7] for commit in args.commits.split(",") if commit.strip()}
    if commits:
        pairs = [pair for pair in pairs if (pair.get("challenger_commit") or "")[:7] in commits]
    title = f"questions resolved in the last {args.resolved_since} days"
    report = render(pairs, title)
    print(report)
    if args.summary:
        with open(args.summary, "w") as file:
            file.write(report)
    if args.output:
        verdicts = {commit: judge(group) for commit, group in by_commit(pairs).items()}
        with open(args.output, "w") as file:
            json.dump({"title": title, "pairs": pairs, "verdicts": verdicts}, file, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
