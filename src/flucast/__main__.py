"""CLI entry point for flucast-metaculus-bot.

Commands:
  python -m flucast dry-run          Fetch live Metaculus + CDC data, print table, save JSON/MD
  python -m flucast submit           Submit forecasts (+ optional private comment) via API token
  python -m flucast backtest         Run strict expanding-window backtest on FluSight history
  python -m flucast list-questions   List open questions for any Metaculus tournament slug
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from datetime import date, timezone, datetime
from pathlib import Path

from flucast.backtest import format_backtest_markdown, run_expanding_backtest
from flucast.data.flusight import load_ed_visits_prop, load_hospital_admissions
from flucast.data.fluview import fetch_delphi_ilinet, fetch_latest_fluview_report
from flucast.data.nhsn import fetch_nhsn_series
from flucast.metaculus.client import (
    FLUSCAST_TOURNAMENT_SLUG,
    MetaculusClient,
)
from flucast.metaculus.harness import FlucastContext, FlucastForecaster, TournamentHarness
from flucast.metaculus.rationale import ForecastRecord, format_post_comment


def _build_live_context(args: argparse.Namespace) -> FlucastContext:
    admissions = load_hospital_admissions(
        local_path=args.flusight_csv,
        use_cache=not args.no_cache,
    )
    latest_us = max(o.obs_date for o in admissions["US"])
    as_of = date.fromisoformat(args.as_of) if args.as_of else latest_us

    ed_visits = {}
    nhsn_data = {}
    fluview = None
    ilinet = []
    if not args.offline:
        try:
            ed_visits = load_ed_visits_prop(use_cache=not args.no_cache)
        except Exception as exc:
            print(f"[warn] ED visits fetch skipped: {exc}", file=sys.stderr)
        for code in ("USA", "VA"):
            try:
                nhsn_data[code] = fetch_nhsn_series(code, since="2025-10-01", use_cache=not args.no_cache)
            except Exception as exc:
                print(f"[warn] NHSN {code} fetch skipped: {exc}", file=sys.stderr)
        try:
            fluview = fetch_latest_fluview_report(as_of=date.today(), use_cache=not args.no_cache)
        except Exception as exc:
            print(f"[warn] FluView HTML fetch skipped: {exc}", file=sys.stderr)
        try:
            ilinet = fetch_delphi_ilinet(use_cache=not args.no_cache)
        except Exception as exc:
            print(f"[warn] Delphi ILINet fetch skipped: {exc}", file=sys.stderr)

    return FlucastContext(
        admissions_by_loc=admissions,
        as_of=as_of,
        ed_visits=ed_visits,
        nhsn_by_jurisdiction=nhsn_data,
        fluview=fluview,
        ilinet=ilinet,
        n_samples=args.samples,
    )


def _format_table(records: list[ForecastRecord]) -> str:
    lines = [
        "| Post | QID | Type | Label | Summary |",
        "| ---: | ---: | --- | --- | --- |",
    ]
    for r in records:
        lbl = r.label or "(single)"
        lines.append(f"| {r.post_id} | {r.question_id} | {r.qtype} | {lbl} | {r.summary} |")
    return "\n".join(lines)


def _run_forecast(args: argparse.Namespace, submit: bool) -> int:
    client = MetaculusClient()
    questions = client.fetch_open_questions(args.tournament)
    if not questions:
        print(f"No open questions found for tournament '{args.tournament}'.")
        return 0

    ctx = _build_live_context(args)
    harness = TournamentHarness([FlucastForecaster(ctx)])
    records, skipped = harness.generate(questions)

    run_ts = datetime.now(tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    out_doc = {
        "generated_at": run_ts,
        "tournament": args.tournament,
        "data_as_of": str(ctx.as_of),
        "n_open_questions": len(questions),
        "n_forecasted": len(records),
        "n_skipped": len(skipped),
        "forecasts": [r.to_dict() for r in records],
        "skipped": [
            {"post_id": q.post_id, "question_id": q.question_id, "title": q.post_title, "qtype": q.qtype}
            for q in skipped
        ],
    }

    json_path = Path(args.output_json)
    md_path = Path(args.output_md)
    json_path.write_text(json.dumps(out_doc, indent=2), encoding="utf-8")

    md_lines = [
        f"# Flucast Forecast Report ({args.tournament})",
        "",
        f"Generated: {run_ts} | Data as of: {ctx.as_of} | Open questions: {len(questions)} | Forecasted: {len(records)}",
        "",
        _format_table(records),
    ]
    if skipped:
        md_lines.extend(["", "## Skipped (no matching model)"])
        for q in skipped:
            md_lines.append(f"- Post {q.post_id} QID {q.question_id} ({q.qtype}): {q.post_title}")
    md_text = "\n".join(md_lines) + "\n"
    md_path.write_text(md_text, encoding="utf-8")

    print(md_text)
    print(f"Saved JSON to {json_path} and Markdown summary to {md_path}")

    if not submit:
        return 0

    if not client.token:
        print("ERROR: METACULUS_TOKEN is not set. Export it or add it as a repo secret.", file=sys.stderr)
        return 2

    by_post: dict[int, list[ForecastRecord]] = defaultdict(list)
    for rec in records:
        client.submit_forecast(rec.question_id, rec.payload)
        print(f"[submitted] post={rec.post_id} qid={rec.question_id} ({rec.qtype})")
        by_post[rec.post_id].append(rec)

    if not args.no_comments:
        for post_id, post_recs in by_post.items():
            comment = format_post_comment(post_recs, str(ctx.as_of))
            client.post_comment(post_id, comment, is_private=not args.public_comments, included_forecast=True)
            vis = "public" if args.public_comments else "private"
            print(f"[commented:{vis}] post={post_id}")
    return 0


def _cmd_list(args: argparse.Namespace) -> int:
    client = MetaculusClient()
    questions = client.fetch_open_questions(args.tournament)
    print(f"Open questions in '{args.tournament}': {len(questions)}")
    for q in questions:
        lbl = f" [{q.label}]" if q.label else ""
        print(f"  post={q.post_id} qid={q.question_id} type={q.qtype} close={q.close_time}{lbl} | {q.post_title}")
    return 0


def _cmd_backtest(args: argparse.Namespace) -> int:
    admissions = load_hospital_admissions(local_path=args.flusight_csv, use_cache=not args.no_cache)
    locations = tuple(x.strip() for x in args.locations.split(",") if x.strip())
    seasons = tuple(x.strip() for x in args.seasons.split(",") if x.strip())
    summary = run_expanding_backtest(
        admissions,
        eval_seasons=seasons,
        locations=locations,
        n_samples=args.samples,
    )
    print(format_backtest_markdown(summary))
    if args.output_json:
        doc = {
            "n_forecasts": summary.n_forecasts,
            "seasons": summary.seasons,
            "locations": summary.locations,
            "horizons": summary.horizons,
            "metrics": summary.metrics,
            "vs_persistence": summary.vs_persistence,
            "vs_seasonal": summary.vs_seasonal,
            "peak_metrics": summary.peak_metrics,
        }
        Path(args.output_json).write_text(json.dumps(doc, indent=2), encoding="utf-8")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="flucast", description="Probabilistic flu forecaster and Metaculus API bot")
    sub = parser.add_subparsers(dest="command", required=True)

    for cmd in ("dry-run", "submit"):
        p = sub.add_parser(cmd, help=f"Fetch live questions/data and {'submit predictions' if cmd == 'submit' else 'save locally'}")
        p.add_argument("--tournament", default=FLUSCAST_TOURNAMENT_SLUG)
        p.add_argument("--flusight-csv", default=None, help="Optional local FluSight CSV override")
        p.add_argument("--as-of", default=None, help="Override forecast origin date (YYYY-MM-DD)")
        p.add_argument("--samples", type=int, default=4000)
        p.add_argument("--output-json", default="forecasts_latest.json")
        p.add_argument("--output-md", default="forecasts_latest.md")
        p.add_argument("--offline", action="store_true", help="Skip secondary CDC/NHSN/FluView HTTP calls")
        p.add_argument("--no-cache", action="store_true", help="Bypass disk cache")
        if cmd == "submit":
            p.add_argument("--no-comments", action="store_true", help="Do not post rationale comments")
            p.add_argument("--public-comments", action="store_true", help="Post public instead of private comments")

    pl = sub.add_parser("list-questions", help="List open questions in any Metaculus tournament slug")
    pl.add_argument("--tournament", default=FLUSCAST_TOURNAMENT_SLUG)

    pb = sub.add_parser("backtest", help="Run strict expanding-window historical backtest")
    pb.add_argument("--flusight-csv", default=None)
    pb.add_argument("--seasons", default="2023-2024,2024-2025,2025-2026")
    pb.add_argument("--locations", default="US,51,06,12,36,48")
    pb.add_argument("--samples", type=int, default=1200)
    pb.add_argument("--output-json", default=None)
    pb.add_argument("--no-cache", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "dry-run":
        return _run_forecast(args, submit=False)
    if args.command == "submit":
        return _run_forecast(args, submit=True)
    if args.command == "list-questions":
        return _cmd_list(args)
    if args.command == "backtest":
        return _cmd_backtest(args)
    raise ValueError(f"Unknown command: {args.command}")


if __name__ == "__main__":
    raise SystemExit(main())
