"""Reproduce the report's event, PUBG and replay sensitivity results from outputs/.

Run: python report_sensitivity.py
To verify the 31 archived PUBG count pairs against the regenerated daily table:
    python report_sensitivity.py --daily-topics data/parquet/daily_topics
The same flag accepts the portable Live-demo/data/parquet/daily_topics directory.
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from replay import measure


OUTPUTS = Path(__file__).resolve().parent / "outputs"
SEED = 42
DRAWS = 20_000
WEEKDAYS = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")


def volume_check(events, minimum):
    enough = (events.before_reviews >= minimum) & (events.after_reviews >= minimum)
    testable = enough & events.has_test
    # Raising the volume floor can only remove alerts from the original 30-review screen.
    alerts = int((testable & events.flagged).sum())
    return {
        "minimum_per_side": minimum, "below_minimum": int((~enough).sum()),
        "volume_eligible": int(enough.sum()), "eligible_without_finite_p": int((enough & ~events.has_test).sum()),
        "testable": int(testable.sum()), "tested_without_alert": int(testable.sum()) - alerts, "alerts": alerts,
    }


def summarize_games(events, controls):
    games = events.groupby("appid", sort=True).agg(
        event_days=("flagged", "size"), event_alerts=("flagged", "sum"), below_minimum=("insufficient", "sum"))
    games = games.join(controls[["sampled_days", "flagged_days"]])
    event_rate = games.event_alerts / games.event_days
    placebo_rate = games.flagged_days / games.sampled_days
    gaps_pp = 100 * (event_rate - placebo_rate).to_numpy()
    draws = np.random.default_rng(SEED).choice(gaps_pp, size=(DRAWS, len(games)), replace=True)
    interval = np.percentile(draws.mean(axis=1), [2.5, 97.5], method="linear")
    return {
        "games": len(games),
        "event_alerts": int(games.event_alerts.sum()), "event_days": int(games.event_days.sum()),
        "event_days_below_review_minimum": int(games.below_minimum.sum()),
        "announcement_volume_checks": [volume_check(events, minimum) for minimum in (30, 50)],
        "placebo_alerts": int(games.flagged_days.sum()), "placebo_days": int(games.sampled_days.sum()),
        "pooled_event_pct": round(100 * games.event_alerts.sum() / games.event_days.sum(), 8),
        "pooled_placebo_pct": round(100 * games.flagged_days.sum() / games.sampled_days.sum(), 8),
        "equal_game_event_pct": round(100 * event_rate.mean(), 8),
        "equal_game_placebo_pct": round(100 * placebo_rate.mean(), 8),
        "equal_game_gap_pp": round(gaps_pp.mean(), 8),
        "percentile_95_interval_pp": interval.round(8).tolist(),
    }


def announcement_alerts():
    events = pd.read_csv(OUTPUTS / "event_impact.csv", parse_dates=["event_date"])
    controls = pd.read_csv(OUTPUTS / "false_alert_rate.csv").set_index("appid", verify_integrity=True).sort_index()
    coverage = pd.read_csv(OUTPUTS / "news_coverage.csv", parse_dates=["review_first_date", "review_last_date"])
    coverage = coverage.set_index("appid", verify_integrity=True).sort_index()
    if events.duplicated(["appid", "event_date"]).any() or not (
        set(events.appid) == set(controls.index) == set(coverage.index)
    ):
        raise ValueError("Expected distinct announcement days and matching games in all three tables")
    np.testing.assert_allclose(controls.false_alert_rate, controls.flagged_days / controls.sampled_days)
    events["has_test"] = np.isfinite(events.filter(regex="^p_")).any(axis=1)
    below = (events.before_reviews < 30) | (events.after_reviews < 30)
    if not below.equals(events.insufficient) or (events.flagged & (below | ~events.has_test)).any():
        raise ValueError("Inconsistent announcement eligibility or flag")
    events = events.join(coverage[["news_count", "review_first_date", "review_last_date"]], on="appid")
    week = pd.Timedelta(days=7)
    early = events.event_date < events.review_first_date + week
    late = events.event_date > events.review_last_date - week
    prehistory = events.event_date < events.review_first_date
    inside = events[~(early | late)]
    if set(inside.appid) != set(controls.index):
        raise ValueError("At least one game lost all announcements under the seven-day boundary")
    return {
        "inputs": ["event_impact.csv", "false_alert_rate.csv", "news_coverage.csv"],
        "estimand": "Mean within-game announcement minus ordinary-date alert rate at 30 reviews per side. "
                    "Every selected date remains in the denominator, including dates without a usable test.",
        "alert_rule": "At least 30 reviews per side, absolute change >= 5 percentage points and Welch p < 0.05 "
                      "on the same overall or topic measure. Testable means enough reviews and at least one finite p.",
        "interval_method": "Sort numeric app IDs. Within each group, resample whole games with replacement, keeping each "
                           "game's event and placebo rates together. Take the 2.5th and 97.5th percentiles of the mean gaps.",
        "draws": DRAWS, "seed_per_group": SEED,
        "limits": "Exploratory variation across the selected high-review games. The sample of 50 placebo days per game is "
                  "held fixed. Only per-game control totals survive. The 50-review check covers announcements only. "
                  "The number of earlier announcements missing at the 500-item cap is unknown. "
                  "Overlapping windows, omitted events and other changes can affect both rates. This is an association.",
        "all_games": summarize_games(events, controls),
        "below_500_news_items": summarize_games(events[events.news_count < 500], controls),
        "at_500_news_items": summarize_games(events[events.news_count == 500], controls),
        "same_seven_day_boundary": {
            "rule": "Keep announcements from first review + 7 days through last review - 7 days inclusive. "
                    "This matches the ordinary-date margins only. Some dates inside may still lack observations.",
            "excluded_early": int(early.sum()), "excluded_late": int(late.sum()),
            "before_first_review": int(prehistory.sum()),
            "before_first_review_empty_both_sides": int((prehistory & (events.before_reviews == 0)
                                                         & (events.after_reviews == 0)).sum()),
            "all_games": summarize_games(inside, controls),
            "below_500_news_items": summarize_games(inside[inside.news_count < 500], controls),
        },
    }


def pubg_complaints(parquet):
    counts = pd.read_csv(OUTPUTS / "pubg_daily_complaints.csv", parse_dates=["date"]).set_index("date", verify_integrity=True)
    replay = pd.read_csv(OUTPUTS / "replay_daily.csv", parse_dates=["date"]).set_index("date", verify_integrity=True)
    pd.testing.assert_series_equal(counts.review_count, replay.review_count)
    rates = counts.complaint_count / counts.review_count
    if not rates.between(0, 1).all():
        raise ValueError("Invalid daily complaint counts")
    if parquet is not None:
        original = pd.read_parquet(parquet, columns=["date", "review_count", "complaint_count", "complaint_rate"],
                                   filters=[("appid", "=", 578080), ("date", ">=", counts.index.min().date()),
                                            ("date", "<=", counts.index.max().date())])
        original["date"] = pd.to_datetime(original.date)
        original = original.set_index("date", verify_integrity=True).sort_index()
        pd.testing.assert_frame_equal(counts, original[counts.columns], check_dtype=False)
        np.testing.assert_allclose(rates, original.complaint_rate, rtol=0, atol=1e-12)

    results = {}
    for event in json.loads((OUTPUTS / "pubg_two_events.json").read_text()):
        day = pd.Timestamp(event["event_date"])
        before = pd.date_range(end=day - pd.Timedelta(days=1), periods=7)
        after = pd.date_range(start=day + pd.Timedelta(days=1), periods=7)
        pre, post = rates.loc[before].copy(), rates.loc[after].copy()
        full = 100 * (post.mean() - pre.mean())
        np.testing.assert_allclose([pre.mean(), post.mean(), full],
                                   [event["complaint_before"], event["complaint_after"], event["complaint_delta_pp"]],
                                   rtol=0, atol=1e-12)
        if (counts.loc[before, "review_count"].sum(), counts.loc[after, "review_count"].sum()) != (
            event["before_reviews"], event["after_reviews"]
        ):
            raise ValueError("Window review totals differ from the original PUBG event")
        pre.index, post.index = before.dayofweek, after.dayofweek
        paired_pp = 100 * (post - pre)
        omissions = {name: round(paired_pp.drop(i).mean(), 8) for i, name in enumerate(WEEKDAYS)}
        results[event["event_date"]] = {
            "before_reviews": event["before_reviews"], "after_reviews": event["after_reviews"],
            "before_mean_daily_complaint_pct": round(100 * pre.mean(), 8),
            "after_mean_daily_complaint_pct": round(100 * post.mean(), 8),
            "full_change_pp": round(full, 8), "omit_one_weekday_pair_pp": omissions,
            "leave_one_pair_out_range_pp": [min(omissions.values()), max(omissions.values())],
        }
    return {
        "inputs": ["pubg_daily_complaints.csv", "pubg_two_events.json", "replay_daily.csv"],
        "count_provenance": "31 UTC dates from the classroom PUBG daily_topics Parquet, reconstructed from all 2,218 "
                            "cleaned reviews in the pilot with the published complaint rule. Each date stores two integer counts.",
        "method": "Exclude the announcement date. Reproduce the archived equal-day before/after complaint means and "
                  "review totals. Drop both occurrences of one weekday and recompute the six-pair mean change.",
        "limits": "Seven omissions describe sensitivity of the effect size to individual weekday pairs. "
                  "Other announcements can affect these windows.",
        "events": results,
    }


def replay_timings():
    summaries = pd.read_csv(OUTPUTS / "replay_runs.csv").set_index("run", verify_integrity=True)
    timings = pd.read_csv(OUTPUTS / "replay_timings.csv.gz")
    if set(timings.run) != set(summaries.index):
        raise ValueError("Timing file and run summary disagree on run IDs")
    results = []
    for run, rows in timings.groupby("run", sort=True):
        summary = summaries.loc[run]
        rows = rows.sort_values("offset")
        first_send, last_write, seen = int(rows.send_ns.iloc[0]), int(rows.parquet_done_ns.max()), int(summary.chart_seen_ns)
        if (not np.array_equal(rows.offset, np.arange(summary.reviews)) or
                not rows.send_ns.is_monotonic_increasing or not (summary.observer_ready_ns < first_send <= last_write <= seen)
                or rows.batch_id.nunique() != summary.microbatches or (rows.groupby("batch_id").parquet_done_ns.nunique() != 1).any()):
            raise ValueError(f"Invalid run timestamps, offsets or batches for run {run}")
        storage = measure(list(rows[["offset", "batch_id", "send_ns", "parquet_done_ns"]].itertuples(index=False, name=None)))
        for key, value in storage.items():
            if not math.isclose(value, summary[key], abs_tol=1e-8):
                raise ValueError(f"Archived {key} disagrees with record timings for run {run}")
        chart_p95 = np.percentile(seen - rows.send_ns, 95, method="inverted_cdf") / 1e6
        if not math.isclose(chart_p95, summary.p95_send_to_chart_upper_bound_ms, abs_tol=1e-8):
            raise ValueError(f"Archived chart percentile disagrees with record timings for run {run}")
        results.append({
            "run": int(run), "records": len(rows), "microbatches": int(summary.microbatches),
            "archived_ordered_review_parity": bool(summary.ordered_review_parity),
            "archived_daily_parity": bool(summary.daily_parity),
            "send_span_s": round((int(rows.send_ns.iloc[-1]) - first_send) / 1e9, 9),
            "first_send_to_first_review_write_s": round((int(rows.parquet_done_ns.min()) - first_send) / 1e9, 9),
            "first_send_to_last_review_write_s": storage["elapsed_seconds"],
            "last_review_write_to_chart_seen_s": round((seen - last_write) / 1e9, 9),
            "first_send_to_chart_seen_s": round((seen - first_send) / 1e9, 9),
            "p95_send_to_review_write_s": round(storage["p95_latency_ms"] / 1000, 9),
            "p95_send_to_chart_seen_upper_bound_s": round(float(chart_p95) / 1000, 9),
            "reviews_per_second_to_last_write": round(storage["reviews_per_second"], 8),
        })
    write_to_chart = [row["last_review_write_to_chart_seen_s"] for row in results]
    return {
        "inputs": ["replay_timings.csv.gz", "replay_runs.csv"],
        "method": "Archived same-host monotonic timestamps. Subtract the final successful review-batch Parquet write "
                  "from the browser's observation of the matching verified chart. Recheck both nearest-rank per-review p95s.",
        "limits": "One chart observation per run includes record verification, daily aggregation, polling and rendering. "
                  "Individual costs were not timed. The bounded replay excludes model inference and live Steam traffic.",
        "last_review_write_to_chart_seen_range_s": [min(write_to_chart), max(write_to_chart)],
        "last_review_write_to_chart_seen_median_s": float(np.median(write_to_chart)),
        "runs": results,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--daily-topics", type=Path, help="also verify the archived PUBG counts against this Parquet table")
    parser.add_argument("--output", type=Path, default=OUTPUTS / "report_sensitivity.json")
    args = parser.parse_args()
    result = {"announcement_alerts": announcement_alerts(), "pubg_complaints": pubg_complaints(args.daily_topics),
              "replay_timings": replay_timings()}
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(args.output)
