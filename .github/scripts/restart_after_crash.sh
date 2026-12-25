#!/usr/bin/env bash
# Start the next run after the forecasting job ended without doing so itself,
# for example because GitHub lost its machine. Used by the restart_job of
# run_bot_on_tournament.yaml, which runs on a machine of its own.
#
# Does nothing if the forecasting loop was never reached: a broken setup would
# otherwise start a new run every minute until someone notices.
#
# Environment: FORECAST_JOB (the job's name), RUN_URL, WORKFLOW_FILE,
# DISCORD_WEBHOOK_URL, GH_TOKEN (needs actions: write).
set -uo pipefail

here=$(dirname "$0")

# The loop step is "in_progress" or completed if it was reached, and "pending",
# "skipped" or missing if not. If GitHub cannot say, start the next run anyway:
# a stopped bot misses questions.
reached=$(gh api "repos/$GITHUB_REPOSITORY/actions/runs/$GITHUB_RUN_ID/jobs" --jq '
  [.jobs[] | select(.name == env.FORECAST_JOB) | .steps[]?
   | select(.name | startswith("Forecast on new questions"))
   | select(.status != "pending" and .status != "queued" and .conclusion != "skipped")]
  | length > 0' 2> /dev/null) || reached=unknown
if [ "$reached" = "false" ]; then
  echo "The forecasting loop was never reached; not starting another run."
  exit 0
fi

if bash "$here/start_next_run.sh"; then
  bash "$here/notify_discord.sh" "cirrus: a forecasting run ended early (GitHub probably lost its machine). Forecasting restarts by itself unless the workflow is disabled. $RUN_URL"
else
  bash "$here/notify_discord.sh" "cirrus: a forecasting run ended early and the next run could not be started. Start it from the Actions tab. $RUN_URL"
  exit 1
fi
