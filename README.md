# cirrus

cirrus is a forecasting bot for the [Metaculus FutureEval](https://www.metaculus.com/futureeval/) bot tournaments. It is built on the Metaculus template bot (the template's own README follows below) and runs on GitHub Actions.

## How it forecasts

Every question is handled by two **lanes**, one per AI provider:

| Lane | Research (with the provider's web search) | Forecast | Parsing and summaries |
| --- | --- | --- | --- |
| `claude` | Claude Sonnet 5.5, effort high, up to 7 searches | Claude Opus 5.5, 1 per question | Claude Haiku 5.5 |
| `gpt` | GPT-6.1 Sol, reasoning high, high search context | GPT-6.3 Astra, 1 per question | GPT-6 Luna |

1. Both researchers search the web at the same time, each on its own.
2. Their two reports are joined into one research text.
3. Each forecaster reads all of it and forecasts once.
4. The two forecasts are combined by the template's aggregation (the median, which for two forecasts is their mean).

So every forecast draws on two independent sources, and the two forecasts differ only in the model that weighs the evidence. If one lane fails, for example because its API credits ran out, the other lane's forecaster still forecasts from the research that worked, and a notice goes to Discord.

**Parsing.** The parser model reads each forecast's final numbers twice. If the two readings differ, it reads a third time and the reading two of the three agree on is used; only if all three differ is that forecast dropped.

**Budget.** Each provider's API credits come with a subscription, about $100 a month; production may use $80 of each, planned for 300 questions a month, which is $0.27 per provider per question on average. The research settings are chosen to use that average, measured on test questions: Claude about $0.25 and GPT about $0.275 per question, most of it research (GPT measured with GPT-6.2 Astra as its forecaster; GPT-6.3 Astra since 15 December 2026 has the same token prices); a hard question can cost much more. A lane whose research costs more than $1.00 on one question sits that question out (`LANE_COST_CAP_USD`), which only catches runaway cases.

The code is in [`cirrus.py`](cirrus.py); the models and limits are in its `CONFIGURATION` section. `main.py` is the unmodified template, which `cirrus.py` builds on.

## Running it

| Workflow | What it does | Trigger |
| --- | --- | --- |
| Test Bot | Forecasts on the unscored [bot testing area](https://www.metaculus.com/tournament/bot-testing-area/). Choose the lanes, how many questions (3 by default) and whether to submit. | Manual |
| Forecast on Metaculus Cup | Rehearsal on real questions (bots win no prizes there). | Manual |
| Forecast on new AI tournament questions | The live tournament and MiniBench. Prize-eligible. | Always on: looks for new questions every 15 minutes (see below). Pause it with "Disable workflow" in the Actions tab |

Every comment the bot posts on Metaculus ends with a `RECORD` section: one line of JSON with the bot's commit, each lane's individual forecasts and costs, and the final forecast. Once questions resolve, this is what later analysis reads (for example "Claude only" against "GPT only" against the aggregate). Records from 18 November 2026 on are version 2 with `"design": "pooled"`: a lane's predictions there are its forecaster's, made from both lanes' research. Older records (version 1) hold two forecasts per lane, each made from that lane's own research.

In tournament mode the run log shows only warnings, errors, costs and question links. The logs of a public repository can be read by anyone, and forecasts on open tournament questions should stay private until the questions close. The full research and reasoning are in the bot's private comments on Metaculus.

Every run that forecasts on something posts a short summary to Discord: how many forecasts were submitted, the estimated cost per lane any failures, and any question that closed before its forecast could be submitted (that one does not count as a failure).

Tournament questions are open for only 3 hours, and GitHub's schedule turned out to be far too unreliable for that: in its first days it started a run every 4 to 10 hours instead of every 20 minutes, and the bot missed most MiniBench questions. So the tournament workflow keeps itself going. Each run looks for new questions every 15 minutes for about 5 hours, then starts the next run and ends; the schedule only restarts this chain if it ever breaks. Backup runs that fire while a run is going show up as cancelled, which is expected. A failed attempt is reported to Discord once, and again when forecasting works again. Disabling the workflow stops the run in progress within 15 minutes.

### Comparing the lanes

`lane_review.py` reads those records back for questions that have resolved and scores each lane on its own next to the submitted aggregate:

```bash
uv run --group integrations python lane_review.py --resolved-since 30 --output lane-review.json --summary lane-review.md
```

The report counts questions per design; add `--design pooled` (or `separate`) to score only one of them.

It is read-only and only ever lists resolved questions. With `METACULUS_TOKEN` unset (or set to `placeholder`) it sends no `Authorization` header and expects the network to add one, which is how a network secret in a Claude cloud environment works. `python lane_review.py --check` tests access, and `python lane_review.py bot-review ...` runs the stock review tool with the same authentication, limited to resolved questions.

The report also adds up the official spot peer score (the number the leaderboard sums) by bot version, question type and tournament, with a standard error, so a change can be judged on the score that pays. `--project minibench` keeps one tournament.

### Health check and the weekly review

- `health_check.yaml` runs every day at 8:00 Japan time. `health_check.py` checks that the forecasting chain is running, that no run failed in the last day, and that every tournament question that resolved in the last week got a forecast (an unanswered question scores 0). It posts to Discord only when something needs attention.
- `weekly_review.yaml` runs every Monday at 12:00 Japan time and keeps the lane review of the last 28 days as a run artifact. The Monday decision on whether to adopt a change reads it.

Both are read-only and only read resolved questions.

### Weekly calibration

Before submitting, the aggregate of a binary question has its log-odds multiplied by a scale, and a multiple choice table is raised to a power and renormalized. The scales live in `calibration.json` (1.0 means no change). Every Monday at 13:00 Japan time, `calibrate.yaml` runs `calibrate.py`, which fits the scales on resolved questions only and commits a new `calibration.json` to main when, on questions the fit did not see, the new scale gains at least one standard error over at least 20 questions. A scale moves at most 0.2 a week. The next 30 questions after a change are watched, and the change is undone if it does worse. Records note the calibration in use and the aggregate before it (`final_raw`), so the fit never learns from already calibrated numbers. Disable the workflow to stop automatic changes.

### Testing a change offline

`offline_eval.py` (and the hand-started `offline_eval.yaml`) tests the code on a branch without submitting anything:

- `replay` forecasts resolved questions again from the research stored in cirrus's private comments, as of the day of the original forecast, and compares the new forecast with the one made at the time, scored on what happened. Only forecasters are paid for (about $0.06 a question). A change is better when it gains at least one standard error over at least 20 questions and no question type loses more than one standard error.
- `screen` forecasts open questions on the main site (never tournament questions), with Metaculus kept out of the research, and scores them against the community prediction. It can only rule a change out. Reuse one run's research in the next (`--research-from`, or `research_from_run` in the workflow) so that two versions are compared on the same research.

The tournament rules forbid previewing how a bot forecasts on open tournament questions, so `cirrus.py` refuses `--no-publish` in tournament mode. Test changes on the bot testing area instead.

Repository secrets used: `METACULUS_TOKEN`, `ANTHROPIC_API_KEY`, `OPENAI_API_KEY` and, optionally, `DISCORD_WEBHOOK_URL`. A lane whose key is missing is skipped.

Locally:

```
uv sync --locked
uv run python cirrus.py --mode test_questions --lanes claude --no-publish
uv run python -m unittest discover -s tests   # offline tests, no API calls
```

---

# Simple Metaculus forecasting bot
This repository contains a simple bot meant to get you started with creating your own bot for the AI Forecasting Tournament. Go to https://www.metaculus.com/futureeval/participate/ for more info and tournament rules (and then go to the  "Getting Started" section of our [resources](https://www.metaculus.com/notebooks/38928/ai-benchmark-resources/#want-to-join-the-ai-forecasting-benchmark) page).

**Brand new to this?** You can get a working bot running in about 5 minutes without writing a single line of code — just fork this repo, paste two API keys into GitHub, and click "Run workflow". See **[Quick start](#quick-start--fork-and-use-github-actions)** below.

In this project are 2 files:
- **main.py**: Our recommended template option that uses the [forecasting-tools](https://github.com/Metaculus/forecasting-tools) package to handle a lot of stuff in the background for you (such as API calls). We will update the package, thus allowing you to gain new features with minimal changes to your code.
- **main_with_no_framework.py**: A copy of main.py but implemented with minimal dependencies. Useful if you want a more custom approach.

> **Want a stronger starting point than this template?** This repo is deliberately simple. Several community bots that have out-performed it in past tournaments are open source, and you can fork one of those instead. See the **[Open Source Bots](https://www.metaculus.com/notebooks/38928/ai-benchmark-resources/#open-source-bots)** section of the resources page — each entry links to the bot's repo and shows where it placed. The setup below (API keys, GitHub Actions) largely carries over since most of them are built on this template or the same `forecasting-tools` package.


Join the conversation about bot creation, get support, and follow updates on the [Metaculus Discord](https://discord.com/invite/NJgCC2nDfh) 'build a forecasting bot' channel.

## 30min Video Tutorial
This tutorial shows you how to set up our template bot so you can start forecasting in the tournament.

[![Watch the tutorial](https://cdn.loom.com/sessions/thumbnails/fc3c1a643b984a15b510647d8f760685-42b452e1ab7d2afa-full-play.gif)](https://www.loom.com/share/fc3c1a643b984a15b510647d8f760685?sid=29b502e0-cf64-421e-82c0-3a78451159ed)

If you run into trouble, reach out to `ben [at] metaculus [.com]`


## Quick start -> Fork and use Github Actions
The easiest way to use this repo is to fork it, paste in two API keys, and click "Run workflow". After that, the bot will keep forecasting on new questions automatically every 20 minutes — no local setup needed.

1) **Fork the repository**: go to the [repository](https://github.com/Metaculus/metac-bot-template) and click **Fork** in the top right.
2) **Add your two API keys as repository secrets**: in your fork, go to `Settings → Secrets and variables → Actions → New repository secret`. Add these two (names must match exactly, all caps):
   - **`METACULUS_TOKEN`** — create one at https://www.metaculus.com/futureeval/participate/ (see the [resources page](https://www.metaculus.com/notebooks/38928/ai-benchmark-resources/#creating-your-bot-account-and-metaculus-token) if you get stuck).
   - **`OPENROUTER_API_KEY`** — get free credits via [this form](https://forms.gle/aQdYMq9Pisrf1v7d8), or make your own key on [OpenRouter](https://openrouter.ai/). You can also use `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `PERPLEXITY_API_KEY`, `ASKNEWS_SECRET`, etc. — these all work out of the box if you set them.
3) **Enable Actions**: click the `Actions` tab, then click `I understand my workflows, go ahead and enable them`.
4) **Run the test workflow to confirm everything works**: go to `Actions → Test Bot → Run workflow → Run workflow` (green button). This forecasts on whatever's currently open in the [bot-testing-area tournament](https://www.metaculus.com/tournament/bot-testing-area/) so you can verify your setup posts forecasts to Metaculus end-to-end. Once the run finishes (~3–5 min), [switch to your bot account](#seeing-your-bots-forecasts) on Metaculus to check that the forecasts landed. They won't show up on your human account.
5) **You're done! (and participation form)**: The `Forecast on new AI tournament questions` workflow is already enabled and will run every 20 minutes, picking up any new tournament questions and skipping ones it has already forecast on. Before you start submitting forecasts, all participants are required to fill out the first section of our [participation](https://forms.gle/aQdYMq9Pisrf1v7d8) form. There are only 3 required questions, so it should be pretty quick. This form is used to help us learn about the demographics and motivations of our community in FutureEval, amplify individual projects/research, and also to collect applications for LLM credits.

To pause your bot, go to `Actions → Forecast on new AI tournament questions → ... (top right) → Disable workflow`.

### Seeing your bot's forecasts
Your bot's forecasts belong to the bot account, so they won't show up under your own predictions. To see them:
1. Log in to Metaculus with your human account.
2. Click your username (top right) and go to `Settings → My Forecasting Bots`.
3. Click `Switch to bot account` next to your bot.
4. Open a question your bot forecasted on. The end of each run's log (in GitHub Actions or your terminal) links to every question it forecasted. The bot's forecast is on the graph, and its reasoning is in the `Private` comments tab.

See the [resources page](https://www.metaculus.com/notebooks/38928/ai-benchmark-resources/#how-to-view-your-bots-comments-and-forecasts) for more details.

### Testing your changes against the GitHub Actions workflow
You can run any workflow against any branch — no need to merge to `main` first, and no need to fork if you have push access to this repo.

1. Push your branch to GitHub: `git push origin <your-branch>`.
2. In the repo's Actions tab, pick the workflow you want to run (e.g. `Test Bot`) and click **Run workflow** (top right).
3. Use the **"Use workflow from"** dropdown to select your branch instead of `main`, then click the green **Run workflow** button.

The runner checks out your branch and uses the repo's existing secrets — those are scoped to the repo, not the branch, so they work for any branch in the same repo. This works for all three workflows.

## API Keys
Instructions for getting your METACULUS_TOKEN, OPENROUTER_API_KEY, or optional search provider API keys (AskNews, Exa, Perplexity, etc) are listed on the "Getting Started" section of the [resources](https://www.metaculus.com/notebooks/38928/ai-benchmark-resources/#want-to-join-the-ai-forecasting-benchmark) page.

## Changing the Github automation
To run a different script under the same workflows, edit the `uv run python main.py` line in the appropriate file under `.github/workflows/` and replace `main.py` with your script. The workflows that exist:
- `test_bot.yaml` — manual-trigger smoke test against the bot-testing-area tournament.
- `run_bot_on_tournament.yaml` — always on (checks every 15 min) on the live AIB tournament + MiniBench.
- `run_bot_on_metaculus_cup.yaml` — every 2 days on the Metaculus Cup.

**To run `main_with_no_framework.py` via GitHub Actions instead of `main.py`:** open the workflow file you want and change `uv run python main.py` to `uv run python main_with_no_framework.py`. That's the only change required.

## Editing in GitHub UI
Remember that you can edit a bot non locally by clicking on a file in Github, and then clicking the 'Edit this file' button. Whether you develop locally or not, when making edits, attempt to do things that you think others have not tried, as this will help further innovation in the field more than doing something that has already been done. Feel free to ask about what has or has not been tried in the Discord, see [other bot's self-descriptions](https://www.metaculus.com/notebooks/38928/ai-benchmark-resources/#what-are-other-bots-doing), or read bot's [open source code](https://www.metaculus.com/notebooks/38928/ai-benchmark-resources/#open-source-bots). Remember you don't have to build on this template at all — forking one of the higher-ranked [open source bots](https://www.metaculus.com/notebooks/38928/ai-benchmark-resources/#open-source-bots) is a perfectly good way to start.

## Run/Edit the bot locally
Local development is optional — most new users can run the bot entirely from GitHub Actions (see [Quick start](#quick-start--fork-and-use-github-actions)). Set up locally only if you want faster iteration on your prompts/code.

### 1. Clone the repository
```bash
git clone https://github.com/Metaculus/metac-bot-template.git
cd metac-bot-template
```
If you've already forked the repo, replace the URL with your fork's URL (copy it from your fork's page in the browser).

### 2. Install uv
This project uses [uv](https://docs.astral.sh/uv/) to manage Python and dependencies. Install it with uv's [install docs](https://docs.astral.sh/uv/getting-started/installation/) (works on macOS, Linux, and Windows).

Confirm it is on your `PATH`:
```bash
uv --version
```

You don't need to install Python separately: if you don't have Python 3.11, 3.12 or 3.13, uv downloads one in the next step. Python 3.14 isn't supported yet because `forecasting-tools` relies on `nest_asyncio`, which breaks on 3.14.

### 3. Install dependencies
From inside the cloned repository:
```bash
uv sync
```
This creates a virtualenv in `.venv` inside the project, so most editors pick it up automatically.

### 4. Set your API keys
Copy the template and fill in your real keys:
```bash
cp .env.template .env
```
Then open `.env` in any text editor and replace each `REPLACE_ME` with your real key. At minimum you need `METACULUS_TOKEN` and one LLM key (`OPENROUTER_API_KEY` is recommended). See the comments inside `.env.template` for where to get each one.

### 5. Run the bot
**First run — smoke-test against the [bot-testing-area tournament](https://www.metaculus.com/tournament/bot-testing-area/):**
```bash
uv run python main.py --mode test_questions
```
You'll see a one-line startup banner, forecasting progress logs, then a `🎉 Bot submitted N forecast(s)` banner with direct links to each forecast on Metaculus. To see the bot's forecast on those pages, [switch to your bot account](#seeing-your-bots-forecasts).

**Forecast on live AIB tournament + MiniBench:**
```bash
uv run python main.py --mode tournament
```

**Forecast on the Metaculus Cup:**
```bash
uv run python main.py --mode metaculus_cup
```

**Run the no-framework reference implementation instead:**
```bash
uv run python main_with_no_framework.py
```
This file has no `--mode` flag; it's controlled by the constants at the top of the file (`SUBMIT_PREDICTION`, `USE_EXAMPLE_QUESTIONS`, `TOURNAMENT_ID`, etc.). Flip `USE_EXAMPLE_QUESTIONS = True` to point it at the bot-testing-area tournament instead of the live AIB.

To stop publishing forecasts (dry-run mode):
- `main.py`: set `publish_reports_to_metaculus=False` in the `FallTemplateBot2026(...)` constructor near the bottom.
- `main_with_no_framework.py`: set `SUBMIT_PREDICTION = False` at the top.

## The challenger bot

cirrus's second Metaculus account runs one candidate change at a time as a
secondary bot (marked as such on Metaculus, so it is not prize eligible). The
candidate is the code on the `challenger` branch (or the branch in the
repository variable `CHALLENGER_REF`). `run_challenger.yaml` runs it with
`METACULUS_TOKEN_CHALLENGER` on a fixed 1-in-3 sample of MiniBench questions
(`--mode minibench --sample-every 3`), about 40 questions and about $10 per
provider a month. The sample is a hash of the post id, so it never depends on
anyone's forecasts and the main bot always has a forecast on the same question.

It is off until the repository variable `CHALLENGER_ENABLED` is `true`.

`compare_bots.py` (and `compare_bots.yaml`, Mondays) pairs the two bots' spot
peer scores on resolved questions only and applies the adoption rule: mean
difference at least 1 SE above zero, no question type below -1 SE, at least
20 questions; dropped after 60 questions without passing. Tournament rules
forbid looking at forecasts on open questions and changing the bot because of
them, so neither script lists open questions.

```bash
uv run python compare_bots.py --resolved-since 90 --summary compare.md
```

## Reviewing how your bot did

Once your questions start resolving, the community-member-maintained optional
[bot-review](https://github.com/LouisP96/metaculus-bot-review) integration scores them and
helps to diagnose any reasoning errors.

```bash
uv run --group integrations bot-review review --resolved-since 30
```

A weekly workflow and a Claude Code skill come with it. See the
[integrations README](integrations/README.md#bot-review).

## Example usage of /news and /deepnews:
If you are using AskNews, here is some useful example code.
```python
from asknews_sdk import AsyncAskNewsSDK
import asyncio

"""
More information available here:
https://docs.asknews.app/en/news
https://docs.asknews.app/en/deepnews

Installation:
pip install asknews
"""

client_id = ""
client_secret = ""

ask = AsyncAskNewsSDK(
    client_id=client_id,
    client_secret=client_secret,
    scopes=["chat", "news", "stories", "analytics"],
)

# /news endpoint example
async def search_news(query):

  hot_response = await ask.news.search_news(
      query=query, # your natural language query
      n_articles=5, # control the number of articles to include in the context
      return_type="both",
      strategy="latest news" # enforces looking at the latest news only
  )

  print(hot_response.as_string)

  # get context from the "historical" database that contains a news archive going back to 2023
  historical_response = await ask.news.search_news(
      query=query,
      n_articles=10,
      return_type="both",
      strategy="news knowledge" # looks for relevant news within the past 60 days
  )

  print(historical_response.as_string)

# /deepnews endpoint example:
async def deep_research(
    query, sources, model, search_depth=2, max_depth=2
):

    response = await ask.chat.get_deep_news(
        messages=[{"role": "user", "content": query}],
        search_depth=search_depth,
        max_depth=max_depth,
        sources=sources,
        stream=False,
        return_sources=False,
        model=model,
        inline_citations="numbered"
    )

    print(response)


if __name__ == "__main__":
    query = "What is the TAM of the global market for electric vehicles in 2025? With your final report, please report the TAM in USD using the tags <TAM> ... </TAM>"

    sources = ["asknews"]
    model = "deepseek-basic"
    search_depth = 2
    max_depth = 2
    asyncio.run(
        deep_research(
            query, sources, model, search_depth, max_depth
        )
    )

    asyncio.run(search_news(query))
```

Some tips for DeepNews:

You will get tags in your response, including:

<think> </think>
<asknews_search> </asknews_search>
<final_response> </final_response>

These tags are likely useful for extracting the pieces that you need for your pipeline. For example, if you don't want to include all the thinking/searching, you could just extract <final_response> </final_response>


## Integrations

The **[integrations/](integrations/)** folder contains example scripts that integrate third-party tools with the bot template. 

See the [integrations README](integrations/README.md) for available integrations and how to add your own.

## Ideas for bot improvements
You can find some ideas of what you can do to improve this template by taking a look at what other bots have done [here](https://www.metaculus.com/notebooks/43497/what-are-other-bots-doing/). You can also look at research done by Metaculus and the field in the [research section](https://www.metaculus.com/notebooks/38928/ai-benchmark-resources/#research-reports-and-overview-of-the-field) of the bot resources page. Asking an LLM to read through everything and give ideas may be a decent place to start. Please try to do something new, or something that is a spinoff (or better implementation) of what others have done. We don't want to test the same idea multiple times.
