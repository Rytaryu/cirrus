"""Daily health check: is cirrus still forecasting on every tournament question?

A missed question scores 0 and a crashed bot scores nothing, so these are the
cheapest points to lose. Two checks, both read-only:

1. The forecasting chain (run_bot_on_tournament.yaml) is alive: a run is going
   or one started recently, and no run in the last day ended in failure.
2. No tournament question that resolved recently was left without a forecast.

    uv run --group integrations python health_check.py --summary health.md

Only resolved questions are fetched from Metaculus. Tournament rules forbid
looking at the bot's forecasts on open questions and then changing the bot, so
nothing here lists them.

Exits 1 when something needs attention, so the workflow can send a notice.
GitHub access uses GH_TOKEN and GITHUB_REPOSITORY; Metaculus access works as in
lane_review.py.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import urllib.request
from datetime import datetime, timedelta, timezone
from typing import Any

from lane_review import UNSCORED_RESOLUTIONS, enable_proxy_auth, uses_proxy_auth

WORKFLOW_FILE = "run_bot_on_tournament.yaml"
# A run loops for about 5 hours and then starts the next one, so a chain with
# no run for longer than this has stopped.
MAX_HOURS_WITHOUT_RUN = 7
FAILURE_WINDOW_HOURS = 24
DEFAULT_MISSED_DAYS = 7
LATE_RESOLUTION_ALLOWANCE = timedelta(days=14)


def _time(value: str | None) -> datetime | None:
    if not value:
        return None
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


# =============================================================================
# CHECKS (no network)
# =============================================================================


def check_chain(runs: list[dict], now: datetime) -> tuple[list[str], list[str]]:
    """
    Problems and plain facts about the forecasting workflow's recent runs.

    :param runs: workflow runs as the GitHub API lists them, newest first
    :param now: the current time
    """
    problems: list[str] = []
    facts: list[str] = []
    if not runs:
        return ["The forecasting workflow has no runs at all."], facts
    active = [run for run in runs if run.get("status") in ("in_progress", "queued", "waiting")]
    newest = max(runs, key=lambda run: run.get("created_at", ""))
    started = _time(newest.get("created_at"))
    hours = None if started is None else (now - started).total_seconds() / 3600
    if active:
        facts.append(f"A forecasting run is going now ({len(active)} active).")
    elif hours is not None and hours > MAX_HOURS_WITHOUT_RUN:
        problems.append(
            f"The forecasting chain has stopped: the newest run started {hours:.1f} hours "
            f"ago and none is going. Start it again from the Actions tab."
        )
    else:
        facts.append(f"The newest forecasting run started {_show_hours(hours)} ago.")
    cutoff = now - timedelta(hours=FAILURE_WINDOW_HOURS)
    failed = [
        run
        for run in runs
        if run.get("conclusion") == "failure"
        and (_time(run.get("created_at")) or now) >= cutoff
    ]
    if failed:
        problems.append(
            f"{len(failed)} forecasting run(s) in the last {FAILURE_WINDOW_HOURS} hours ended "
            f"with failed attempts: " + ", ".join(run.get("html_url", "?") for run in failed)
        )
    return problems, facts


def _show_hours(hours: float | None) -> str:
    return "an unknown time" if hours is None else f"{hours:.1f} hours"


def check_missed(outcomes: list[Any]) -> tuple[list[str], list[str]]:
    """
    Problems and facts about recently resolved tournament questions.

    :param outcomes: QuestionOutcome objects for resolved tournament questions
    """
    scored = [o for o in outcomes if o.resolution not in UNSCORED_RESOLUTIONS]
    missed = [o for o in scored if not o.forecasted]
    facts = [
        f"{len(scored)} tournament questions resolved in the window; "
        f"cirrus forecast {len(scored) - len(missed)} of them."
    ]
    if not missed:
        return [], facts
    listed = "; ".join(f"{o.title or o.question_id} ({o.url})" for o in missed[:10])
    more = f" and {len(missed) - 10} more" if len(missed) > 10 else ""
    return [
        f"{len(missed)} resolved tournament question(s) had no forecast from cirrus, "
        f"and each scores 0: {listed}{more}"
    ], facts


def render(problems: list[str], facts: list[str], now: datetime) -> str:
    """The check's result as a short markdown report."""
    verdict = "Needs attention" if problems else "Healthy"
    lines = [f"# cirrus health check: {verdict}", "", f"Checked {now:%Y-%m-%d %H:%M} UTC.", ""]
    if problems:
        lines += ["## Problems", ""] + [f"- {problem}" for problem in problems] + [""]
    lines += ["## Facts", ""] + [f"- {fact}" for fact in facts]
    return "\n".join(lines) + "\n"


# =============================================================================
# FETCHING
# =============================================================================


def fetch_runs(repository: str, token: str) -> list[dict]:
    """The forecasting workflow's latest runs from the GitHub API, newest first."""
    url = (
        f"https://api.github.com/repos/{repository}/actions/workflows/"
        f"{WORKFLOW_FILE}/runs?per_page=30"
    )
    request = urllib.request.Request(
        url,
        headers={
            "Authorization": f"Bearer {token}",
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
        },
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        return json.load(response).get("workflow_runs", [])


def fetch_resolved_tournament_outcomes(days: int) -> list[Any]:
    """Questions in the current tournaments that resolved in the last ``days`` days."""
    from forecasting_tools.helpers.metaculus_client import ApiFilter, MetaculusClient
    from metaculus_bot_review.client import ReviewClient
    from metaculus_bot_review.outcomes import get_outcomes_for_posts

    client = ReviewClient(sleep_seconds_between_requests=0.7)
    cutoff = datetime.now(tz=timezone.utc) - timedelta(days=days)
    api_filter = ApiFilter(
        allowed_statuses=["resolved"],
        allowed_tournaments=[
            MetaculusClient.CURRENT_AI_COMPETITION_ID,
            MetaculusClient.CURRENT_MINIBENCH_ID,
        ],
        scheduled_resolve_time_gt=cutoff - LATE_RESOLUTION_ALLOWANCE,
        group_question_mode="unpack_subquestions",
    )
    listed = asyncio.run(
        client.get_questions_matching_filter(
            api_filter, num_questions=1000, error_if_question_target_missed=False
        )
    )
    post_ids = list(dict.fromkeys(question.id_of_post for question in listed))
    outcomes = get_outcomes_for_posts(post_ids, client)  # type: ignore[arg-type]
    return [
        outcome
        for outcome in outcomes
        if outcome.status == "resolved"
        and outcome.actual_resolve_time is not None
        and outcome.actual_resolve_time >= cutoff
    ]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Check that cirrus is still forecasting")
    parser.add_argument("--missed-days", type=int, default=DEFAULT_MISSED_DAYS,
                        help="look for unanswered questions that resolved in the last DAYS days")
    parser.add_argument("--summary", help="write the markdown report to this file")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    now = datetime.now(tz=timezone.utc)
    problems: list[str] = []
    facts: list[str] = []

    repository, token = os.getenv("GITHUB_REPOSITORY"), os.getenv("GH_TOKEN")
    if repository and token:
        try:
            found, said = check_chain(fetch_runs(repository, token), now)
            problems += found
            facts += said
        except Exception as error:  # noqa: BLE001 - report, do not crash
            problems.append(f"Could not read the workflow runs: {type(error).__name__}: {error}")
    else:
        facts.append("GITHUB_REPOSITORY or GH_TOKEN is not set, so the workflow was not checked.")

    try:
        if uses_proxy_auth():
            enable_proxy_auth()
        found, said = check_missed(fetch_resolved_tournament_outcomes(args.missed_days))
        problems += found
        facts += said
    except Exception as error:  # noqa: BLE001 - report, do not crash
        problems.append(f"Could not read resolved questions: {type(error).__name__}: {error}")

    report = render(problems, facts, now)
    print(report)
    if args.summary:
        with open(args.summary, "w") as file:
            file.write(report)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
