"""Try a change to cirrus without submitting anything.

Two cheap tests that run the code checked out (a candidate branch, or main):

replay
    Forecast resolved questions again from the research cirrus stored in its
    private comments, as of the day the forecast was made (no web search, so
    only the forecasters are paid for, about $0.06 a question). Each new
    forecast is scored against what happened and compared with the aggregate
    the bot made at the time (before calibration). This is the test that can
    adopt a forecaster change.

screen
    Forecast open questions on Metaculus's main site (not the tournaments) and
    compare with the community prediction, which stands in for the outcome.
    The research is told not to use Metaculus, and lines that mention it are
    removed. Nothing is submitted. It is only good for throwing out bad ideas
    early: agreeing with the crowd is not the same as being right, so a screen
    result never adopts a change. Save the research of one run (--output) and
    reuse it in the next (--research-from), so that two versions are compared
    on the same research and the second run pays for forecasts only.

compare
    Line two output files up question by question.

    uv run --group integrations python offline_eval.py replay --resolved-since 60 \
        --max-questions 40 --budget-usd 3 --output replay.json --summary replay.md
    uv run --group integrations python offline_eval.py screen --max-questions 30 \
        --budget-usd 8 --output screen-main.json
    uv run --group integrations python offline_eval.py screen --research-from screen-main.json \
        --output screen-candidate.json
    uv run --group integrations python offline_eval.py compare screen-main.json screen-candidate.json

Tournament rules forbid looking at the bot's forecasts on open tournament
questions and changing the bot because of them. Neither mode touches open
tournament questions: replay reads resolved ones only, and screen skips any
question in a tournament.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import re
import statistics
import sys
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from unittest import mock

from lane_review import UNSCORED_RESOLUTIONS, enable_proxy_auth, standing_record, uses_proxy_auth

KINDS = ("binary", "multiple_choice")
MIN_PROBABILITY = 0.001
MIN_QUESTIONS = 20
SCREEN_MIN_FORECASTERS = 20
SCREEN_MIN_DAYS_OPEN = 7
NO_METACULUS = (
    "Do not use metaculus.com and do not report Metaculus forecasts or community "
    "predictions; other sources only."
)


# =============================================================================
# PURE HELPERS (no network)
# =============================================================================


def extract_research(comment: str) -> str | None:
    """The research text from one of cirrus's comments, or None if it isn't there."""
    match = re.search(r"\n## Report 1 Research\n(.*?)\n# FORECASTS", comment, re.DOTALL)
    if not match:
        return None
    research = match.group(1).strip()
    return research or None


def strip_metaculus(research: str) -> str:
    """Drop every line that mentions Metaculus, so the screen can't copy the crowd."""
    return "\n".join(
        line for line in research.splitlines() if "metaculus" not in line.lower()
    )


def points(prediction: Any, resolution: str | None, kind: str | None) -> float | None:
    """
    100 * ln(probability given to what happened).

    Between two forecasts of ours on one question, the difference of these is
    the difference in peer score, whatever the other forecasters did.
    """
    if kind == "binary" and isinstance(prediction, (int, float)) and resolution in ("yes", "no"):
        p = prediction if resolution == "yes" else 1 - prediction
    elif kind == "multiple_choice" and isinstance(prediction, dict) and resolution in prediction:
        p = prediction[resolution]
    else:
        return None
    return 100 * math.log(min(max(p, MIN_PROBABILITY), 1 - MIN_PROBABILITY))


def expected_points(probability: float, community: float) -> float:
    """
    Points a binary forecast would earn on average if the community were right.

    100 * (q ln p + (1 - q) ln (1 - p)). Higher is better; it is highest at p = q.
    """
    p = min(max(probability, MIN_PROBABILITY), 1 - MIN_PROBABILITY)
    q = min(max(community, 0.0), 1.0)
    return 100 * (q * math.log(p) + (1 - q) * math.log(1 - p))


def paired(differences: list[float]) -> dict:
    spread = statistics.stdev(differences) if len(differences) > 1 else 0.0
    return {
        "questions": len(differences),
        "mean": round(statistics.fmean(differences), 2) if differences else 0.0,
        "standard_error": round(spread / math.sqrt(len(differences)), 2) if differences else 0.0,
    }


def judge(cases: list[dict]) -> dict:
    """
    The adoption rule on per-question differences (candidate minus baseline).

    Adopt when, over at least MIN_QUESTIONS questions, the mean gain is at least
    one standard error and no question type loses more than one standard error.
    """
    usable = [case for case in cases if case.get("difference") is not None]
    overall = paired([case["difference"] for case in usable])
    by_kind = {}
    for kind in KINDS:
        mine = [case["difference"] for case in usable if case["kind"] == kind]
        if mine:
            by_kind[kind] = paired(mine)
    worse = [
        kind for kind, result in by_kind.items()
        if result["mean"] < 0 and -result["mean"] > result["standard_error"]
    ]
    passes = (
        overall["questions"] >= MIN_QUESTIONS
        and overall["mean"] > 0
        and overall["mean"] >= overall["standard_error"]
        and not worse
    )
    if overall["questions"] < MIN_QUESTIONS:
        verdict = f"Not enough questions ({overall['questions']} of {MIN_QUESTIONS})"
    elif passes:
        verdict = "Better by at least one standard error"
    elif worse:
        verdict = "Worse on " + ", ".join(worse)
    else:
        verdict = "No clear difference"
    return {"overall": overall, "by_kind": by_kind, "passes": passes, "verdict": verdict}


def render(title: str, result: dict, cases: list[dict], cost: float, note: str) -> str:
    overall = result["overall"]
    lines = [
        f"# {title}: {result['verdict']}",
        "",
        note,
        "",
        f"Mean difference {overall['mean']} points per question over {overall['questions']} "
        f"questions (standard error {overall['standard_error']}). Cost ${cost:.2f}.",
        "",
        "| type | questions | mean difference | standard error |",
        "|---|---|---|---|",
    ]
    for kind, by in result["by_kind"].items():
        lines.append(f"| {kind} | {by['questions']} | {by['mean']} | {by['standard_error']} |")
    failed = [case for case in cases if case.get("error")]
    if failed:
        lines += ["", f"{len(failed)} question(s) failed and are left out."]
    return "\n".join(lines) + "\n"


def frozen_clock(moment: datetime):
    """Patches that make the bot's prompts say today is ``moment``."""
    class Frozen(datetime):
        @classmethod
        def now(cls, tz=None):  # type: ignore[override]
            return moment.astimezone(tz) if tz else moment.astimezone(timezone.utc).replace(tzinfo=None)

    import pendulum

    def pendulum_now(tz: Any = None) -> Any:
        return pendulum.instance(moment).in_timezone(tz or "UTC")

    return [
        mock.patch("main.datetime", Frozen),
        mock.patch("cirrus.datetime", Frozen),
        mock.patch("pendulum.now", pendulum_now),
    ]


def compare_files(first: dict, second: dict) -> list[dict]:
    """Cases present in both files, with second minus first as the difference."""
    earlier = {case["question_id"]: case for case in first["cases"] if case.get("points") is not None}
    cases = []
    for case in second["cases"]:
        before = earlier.get(case["question_id"])
        if before is None or case.get("points") is None:
            continue
        cases.append({**case, "difference": round(case["points"] - before["points"], 3)})
    return cases


# =============================================================================
# THE BOT, OFFLINE
# =============================================================================


def make_bot(stored_research: dict[str, str], hide_metaculus: bool):
    import cirrus

    class OfflineCirrus(cirrus.Cirrus):
        """cirrus that never publishes, can reuse research, and skips calibration."""

        def __init__(self) -> None:
            super().__init__(
                publish_reports_to_metaculus=False,
                skip_previously_forecasted_questions=False,
            )
            # Compare raw aggregates: calibration (where the bot has it) is
            # fitted separately.
            if hasattr(self, "calibration"):
                self.calibration = {"version": 0}
            self.research_used: dict[str, str] = {}

        async def run_research(self, question):  # type: ignore[override]
            url = question.page_url
            if url in stored_research:
                research = stored_research[url]
            else:
                research = await super().run_research(question)
                if hide_metaculus:
                    research = strip_metaculus(research)
            self.research_used[url] = research
            return research

        @staticmethod
        def _research_prompt(question) -> str:  # type: ignore[override]
            base = cirrus.Cirrus._research_prompt(question)
            return f"{base}\n\n{NO_METACULUS}" if hide_metaculus else base

    return OfflineCirrus()


def total_cost(bot: Any) -> float:
    return sum(sum(stats.costs) for stats in bot.lane_stats.values())


def forecast_one(bot: Any, question: Any, moment: datetime | None) -> Any:
    """The bot's raw aggregate for one question, as of ``moment`` if given."""
    import cirrus

    # A semaphore belongs to the event loop that first used it, and every
    # question runs in a new loop.
    bot._research_limiter = asyncio.Semaphore(cirrus.MAX_CONCURRENT_RESEARCH)
    patches = frozen_clock(moment) if moment else []
    for patch in patches:
        patch.start()
    try:
        reports = asyncio.run(bot.forecast_questions([question], return_exceptions=True))
    finally:
        for patch in patches:
            patch.stop()
    report = reports[0]
    if isinstance(report, BaseException):
        raise report
    return cirrus.compact_prediction(report.prediction)


# =============================================================================
# REPLAY
# =============================================================================


def fetch_replay_cases(days: int, max_comments: int, commits: set[str] | None) -> list[dict]:
    """Resolved binary and multiple choice questions with their stored research."""
    from metaculus_bot_review.client import ReviewClient
    from metaculus_bot_review.outcomes import get_recently_resolved_outcomes

    from cirrus import read_record

    client = ReviewClient(sleep_seconds_between_requests=0.7)
    user_id = client.get_current_user_id()
    outcomes = [
        outcome
        for outcome in get_recently_resolved_outcomes(days, client)
        if outcome.status == "resolved"
        and outcome.resolution not in UNSCORED_RESOLUTIONS
        and outcome.question_type in KINDS
    ]
    post_ids = {outcome.post_id for outcome in outcomes}
    records: dict[int, list[dict]] = defaultdict(list)
    for comment in client.get_own_comments(is_private=True, user_id=user_id, max_comments=max_comments):
        if comment.on_post not in post_ids:
            continue
        text = client.get_comment(comment.id).text if comment.is_text_archived else comment.text
        record, research = read_record(text), extract_research(text)
        if record and research:
            records[record["question"]["id"]].append({**record, "_research": research})
    cases = []
    for outcome in outcomes:
        record = standing_record(records[outcome.question_id], outcome.spot_scoring_time)
        if record is None or (commits and record.get("commit") not in commits):
            continue
        cases.append({
            "post_id": outcome.post_id,
            "question_id": outcome.question_id,
            "kind": outcome.question_type,
            "resolution": outcome.resolution,
            "time": record["time"],
            "commit": record.get("commit"),
            "baseline": record.get("final_raw", record.get("final")),
            "research": record["_research"],
        })
    return cases


def find_question(client: Any, post_id: int, question_id: int) -> Any | None:
    found = client.get_question_by_post_id(post_id, group_question_mode="unpack_subquestions")
    for question in found if isinstance(found, list) else [found]:
        if question.id_of_question == question_id:
            return question
    return None


def run_replay(args: argparse.Namespace) -> dict:
    from forecasting_tools.helpers.metaculus_client import MetaculusClient

    commits = set(args.commits.split(",")) if args.commits else None
    cases = fetch_replay_cases(args.resolved_since, args.max_comments, commits)
    cases.sort(key=lambda case: case["time"], reverse=True)
    cases = cases[: args.max_questions]
    client = MetaculusClient()
    stored: dict[str, str] = {}
    bot = make_bot(stored, hide_metaculus=False)
    done = []
    for case in cases:
        if total_cost(bot) >= args.budget_usd:
            print(f"Budget of ${args.budget_usd} reached; stopping.", file=sys.stderr)
            break
        result = {key: value for key, value in case.items() if key != "research"}
        try:
            question = find_question(client, case["post_id"], case["question_id"])
            if question is None:
                raise LookupError("question not found in its post")
            stored.clear()
            stored[question.page_url] = case["research"]
            moment = datetime.fromisoformat(case["time"].replace("Z", "+00:00"))
            candidate = forecast_one(bot, question, moment)
            new = points(candidate, case["resolution"], case["kind"])
            old = points(case["baseline"], case["resolution"], case["kind"])
            result.update(candidate=candidate, points=new, baseline_points=old,
                          difference=None if new is None or old is None else round(new - old, 3))
        except Exception as error:  # noqa: BLE001 - one bad question must not stop the run
            result["error"] = f"{type(error).__name__}: {str(error)[:200]}"
        done.append(result)
    return {"mode": "replay", "cases": done, "cost": round(total_cost(bot), 4)}


# =============================================================================
# SCREEN
# =============================================================================


def fetch_screen_questions(limit: int) -> list[Any]:
    """Open binary questions on the main site with a community prediction, no tournaments."""
    from forecasting_tools.helpers.metaculus_client import ApiFilter, MetaculusClient

    client = MetaculusClient()
    api_filter = ApiFilter(
        allowed_types=["binary"],
        allowed_statuses=["open"],
        community_prediction_exists=True,
        num_forecasters_gte=SCREEN_MIN_FORECASTERS,
        close_time_gt=datetime.now(timezone.utc) + timedelta(days=SCREEN_MIN_DAYS_OPEN),
        is_in_main_feed=True,
        order_by="-published_time",
    )
    questions = asyncio.run(
        client.get_questions_matching_filter(
            api_filter, num_questions=limit * 3, error_if_question_target_missed=False
        )
    )
    tournaments = {
        str(MetaculusClient.CURRENT_AI_COMPETITION_ID), "minibench", "fall-futureeval-2026",
    }
    chosen = [
        question for question in questions
        if getattr(question, "community_prediction_at_access_time", None) is not None
        and not (set(question.tournament_slugs) & tournaments)
    ]
    return chosen[:limit]


def run_screen(args: argparse.Namespace) -> dict:
    stored: dict[str, str] = {}
    # With reused research, also reuse the community prediction it was scored
    # against, so the two runs are judged on exactly the same targets.
    earlier_community: dict[int, float] = {}
    if args.research_from:
        earlier = json.loads(Path(args.research_from).read_text())
        stored = {case["url"]: case["research"] for case in earlier["cases"] if case.get("research")}
        earlier_community = {
            case["question_id"]: case["community"] for case in earlier["cases"] if case.get("research")
        }
        wanted = {case["question_id"] for case in earlier["cases"] if case.get("research")}
        questions = [q for q in fetch_screen_questions(args.max_questions * 3)
                     if q.id_of_question in wanted][: args.max_questions]
    else:
        questions = fetch_screen_questions(args.max_questions)
    bot = make_bot(stored, hide_metaculus=True)
    done = []
    for question in questions:
        if total_cost(bot) >= args.budget_usd:
            print(f"Budget of ${args.budget_usd} reached; stopping.", file=sys.stderr)
            break
        community = earlier_community.get(
            question.id_of_question, question.community_prediction_at_access_time
        )
        result = {
            "post_id": question.id_of_post,
            "question_id": question.id_of_question,
            "url": question.page_url,
            "kind": "binary",
            "community": community,
        }
        try:
            candidate = forecast_one(bot, question, None)
            result.update(candidate=candidate, points=round(expected_points(candidate, community), 3))
        except Exception as error:  # noqa: BLE001
            result["error"] = f"{type(error).__name__}: {str(error)[:200]}"
        result["research"] = bot.research_used.get(question.page_url)
        done.append(result)
    return {"mode": "screen", "cases": done, "cost": round(total_cost(bot), 4)}


# =============================================================================
# COMMAND LINE
# =============================================================================


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Test a change to cirrus without submitting")
    modes = parser.add_subparsers(dest="mode", required=True)
    replay = modes.add_parser("replay", help="re-forecast resolved questions from stored research")
    replay.add_argument("--resolved-since", type=int, default=60, metavar="DAYS")
    replay.add_argument("--commits", help="only questions first forecast by these commits (comma separated)")
    replay.add_argument("--max-comments", type=int, default=3000)
    screen = modes.add_parser("screen", help="forecast open main-site questions, compare with the crowd")
    screen.add_argument("--research-from", help="reuse the research saved in an earlier screen's output")
    for sub in (replay, screen):
        sub.add_argument("--max-questions", type=int, default=40)
        sub.add_argument("--budget-usd", type=float, default=3.0)
        sub.add_argument("--output", help="write every case to this json file")
        sub.add_argument("--summary", help="write the markdown report to this file")
    compare = modes.add_parser("compare", help="compare two output files question by question")
    compare.add_argument("first")
    compare.add_argument("second")
    compare.add_argument("--summary")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.mode == "compare":
        first, second = (json.loads(Path(name).read_text()) for name in (args.first, args.second))
        cases = compare_files(first, second)
        result = judge(cases)
        note = f"{args.second} minus {args.first}, on the questions both answered."
        if first.get("mode") == "screen":
            note += " Screen results can only rule a change out, never adopt it."
        report = render("Comparison", result, cases, second.get("cost", 0.0), note)
    else:
        if uses_proxy_auth():
            enable_proxy_auth()
        output = run_replay(args) if args.mode == "replay" else run_screen(args)
        if args.output:
            Path(args.output).write_text(json.dumps(output, indent=2))
        if args.mode == "replay":
            result = judge(output["cases"])
            note = ("This code, forecasting again from the stored research, minus what the bot "
                    "forecast at the time (before calibration), scored on what happened.")
        else:
            usable = [case for case in output["cases"] if case.get("points") is not None]
            result = judge([])
            result["verdict"] = f"{len(usable)} questions forecast"
            note = ("Points if the community prediction were right. Compare two runs with "
                    "`offline_eval.py compare` to judge a change.")
        report = render(args.mode.capitalize(), result, output["cases"], output["cost"], note)
    print(report)
    if args.summary:
        Path(args.summary).write_text(report)
    return 0


if __name__ == "__main__":
    sys.exit(main())
