# Flucast Metaculus Bot Activation Guide

This takes about 60 seconds once you have a browser tab open.

## 1. Create a free Metaculus account and get an API token

1. Sign up or log in at https://www.metaculus.com/
2. Open your account settings (top-right avatar, then Settings) and scroll to the API token section.
3. Copy your personal API token. Keep it private and never commit it to git.

Note on tournament rules: Flucasting Tournament 2026/27 (`flucasting-2026`) marks `bot_leaderboard_status` as `exclude_and_show`. Bot-flagged accounts appear on the separate bot leaderboard and do not qualify for the human prize pool, so review the `dry-run` output before submitting on a human account, or use a dedicated bot account for AI bot tournaments (`minibench` and FutureEval).

## 2. Option A: Run automatically every Friday on GitHub Actions

1. Open https://github.com/baijl9924/flucast-metaculus-bot/settings/secrets/actions
2. Click New repository secret.
3. Set Name to `METACULUS_TOKEN` and Value to the token you copied.
4. Click Add secret.
5. Open the Actions tab, select Weekly Flu Forecast, and click Run workflow (choose `dry-run` first to inspect the artifact table, then `submit` when ready).

After that, `.github/workflows/weekly-forecast.yml` runs every Friday at 18:00 UTC (after CDC FluView and FluSight publish weekly updates) and uploads `forecasts_latest.json` and `forecasts_latest.md` as artifacts for 30 days. When `METACULUS_TOKEN` is absent, the workflow safely falls back to `dry-run`.

## 3. Option B: Run one command locally

```bash
git clone https://github.com/baijl9924/flucast-metaculus-bot.git
cd flucast-metaculus-bot
python3 -m pip install -e .

# Preview all live forecasts first (no token needed)
python3 -m flucast dry-run

# Submit live forecasts plus private rationale comments
METACULUS_TOKEN=your_token_here python3 -m flucast submit
```

Useful flags:
- `--no-comments` skips posting private rationale notes attached to your forecasts.
- `--public-comments` posts public reasoning comments instead of private notes.
- `--tournament minibench` lists or targets another Metaculus tournament slug.

## 4. Reusing the harness for MiniBench and Spring 2027 FutureEval

List open questions on another tournament without modifying code:

```bash
python3 -m flucast list-questions --tournament minibench
```

When Spring 2027 FutureEval opens, pass its tournament slug to `list-questions` or register a custom class implementing `QuestionForecaster` in `src/flucast/metaculus/harness.py`. The API client handles pagination guards, `Retry-After` backoff on HTTP 429, binary/multiple-choice payloads, and exact Metaculus CDF validation for numeric, discrete, date, and log-scaled questions.
