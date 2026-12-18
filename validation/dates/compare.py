"""Compare announcement and ordinary dates from the same games under identical eligibility rules."""
import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ttest_ind

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from event_impact import TOPICS
from report_sensitivity import DRAWS, OUTPUTS, SEED, summarize_games

WEEK = pd.Timedelta(days=7)
MEASURES = ["complaint_count", *TOPICS[1:]]


def windows(app, daily, posts):
    """Retain all recorded announcements, plus review dates outside their 15-day blocks."""
    first, last = daily.index.min(), daily.index.max()
    calendar = pd.date_range(min(posts.min(), first) - WEEK, max(posts.max(), last) + WEEK)
    counts = daily.reindex(calendar, fill_value=0)
    reviews = counts.review_count.to_numpy()
    rates = counts[MEASURES].div(counts.review_count.replace(0, np.nan), axis=0).to_numpy()
    announcement = calendar.isin(posts)
    nearby = np.convolve(announcement, np.ones(15, dtype=int), mode="same") - announcement
    in_range = (calendar >= first + WEEK) & (calendar <= last - WEEK)
    idx = np.flatnonzero(announcement | (in_range & (reviews > 0) & (nearby == 0)))
    frame = pd.DataFrame(dict(appid=app, date=calendar[idx], announcement=announcement[idx],
                              nearby_dates=nearby[idx], center_reviews=reviews[idx], in_range=in_range[idx]))
    sides = []
    for side, offsets in (("before", np.arange(-7, 0)), ("after", np.arange(1, 8))):
        days = idx[:, None] + offsets
        frame[f"{side}_reviews"] = reviews[days].sum(axis=1)
        frame[f"{side}_observed_days"] = (reviews[days] > 0).sum(axis=1)
        sides.append(rates[days])
    return frame, sides


def screen(daily, events):
    groups = [windows(app, days.set_index("date"), events.loc[events.appid == app, "event_date"])
              for app, days in daily.groupby("appid")]
    frame = pd.concat([g[0] for g in groups], ignore_index=True)
    before, after = [np.concatenate(batch) for batch in zip(*(g[1] for g in groups))]
    # Batch identical window lengths. Missing review days contribute neither a zero nor an observation.
    p = np.full((len(frame), len(TOPICS)), np.nan)
    delta = np.full_like(p, np.nan)
    for (n, m), rows in frame.groupby(["before_observed_days", "after_observed_days"]).indices.items():
        if min(n, m) == 0:
            continue
        a, b = [week[rows][np.isfinite(week[rows, :, 0])].reshape(len(rows), days, len(TOPICS))
                for week, days in ((before, n), (after, m))]
        delta[rows] = 100 * (b.mean(axis=1) - a.mean(axis=1))
        if min(n, m) >= 2:
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", "Precision loss occurred", RuntimeWarning)
                p[rows] = ttest_ind(a, b, axis=1, equal_var=False).pvalue
    for i, topic in enumerate(TOPICS):
        frame[f"delta_{topic}_pp"] = delta[:, i]
        frame[f"p_{topic}"] = p[:, i]
    frame["valid_tests"] = np.isfinite(p).sum(axis=1)
    volume = frame[["before_reviews", "after_reviews"]].min(axis=1)
    hit = ((p < .05) & (np.abs(delta) >= 5)).any(axis=1)
    for minimum in (30, 50):
        frame[f"alert_{minimum}"] = (volume >= minimum) & hit
        frame[f"eligible_{minimum}"] = (frame.in_range & (frame.center_reviews > 0)
                                       & (volume >= minimum) & (frame.valid_tests > 0))
    return frame


def result(events, controls):
    """Resample paired games, retaining both rates together and giving each game equal weight."""
    shared = set(events.appid) & set(controls.index)
    selected = events[events.appid.isin(shared)].copy()
    selected["insufficient"] = (selected.before_reviews < 30) | (selected.after_reviews < 30)
    selected["has_test"] = np.isfinite(selected.filter(regex="^p_")).any(axis=1)
    summary = summarize_games(selected, controls)
    for key in ["announcement_volume_checks", "event_days_below_review_minimum"]:
        del summary[key]
    return summary


def compare(frame, original, controls, coverage):
    events = frame[frame.announcement].merge(original, left_on=["appid", "date"], right_on=["appid", "event_date"],
                                              suffixes=("", "_old"), validate="1:1")
    if len(events) != len(original) or len(events) != 5878:
        raise ValueError("Missing original announcement dates")
    differences = {}
    for key in ["before_reviews", "after_reviews", *[f"delta_{t}_pp" for t in TOPICS], *[f"p_{t}" for t in TOPICS]]:
        equal = np.isclose(events[key], events[f"{key}_old"], atol=1e-10, rtol=0, equal_nan=True)
        differences[key] = int((~equal).sum())
    for topic in TOPICS:
        flags = ((events.before_reviews >= 30) & (events.after_reviews >= 30)
                 & (events[f"delta_{topic}_pp"].abs() >= 5) & (events[f"p_{topic}"] < .05))
        differences[f"flagged_{topic}"] = int((flags != events[f"flagged_{topic}"]).sum())
    differences["flagged"] = int((events.alert_30 != events.flagged).sum())
    print(f"Rebuilt {len(events):,} archived dates · {sum(differences.values())} field differences")
    old = original.merge(events[["appid", "event_date", "nearby_dates", "in_range"]], on=["appid", "event_date"])
    old["capped"] = old.appid.map(coverage.news_count) == 500
    archived = {"all": result(old, controls), "overlap_dates": int((old.nearby_dates > 0).sum()),
                "overlap_alerts": int(((old.nearby_dates > 0) & old.flagged).sum())}
    inside = old[old.in_range]
    isolated = inside[inside.nearby_dates == 0]
    archived["calendar"] = result(inside, controls)
    archived["isolated"] = result(isolated, controls)
    archived["isolated_uncapped"] = result(isolated[~isolated.capped], controls)
    frame["capped"] = frame.appid.map(coverage.news_count) == 500
    comparisons = {}
    for minimum in (30, 50):
        eligible = frame[frame[f"eligible_{minimum}"]].copy()
        eligible["flagged"] = eligible[f"alert_{minimum}"]
        ordinary = eligible[~eligible.announcement].groupby("appid").flagged.agg(sampled_days="size", flagged_days="sum")
        for name, subset in [("all", eligible), ("isolated", eligible[eligible.nearby_dates == 0])]:
            for cap in (True, False):
                key = f"{minimum}_{name}" + ("" if cap else "_uncapped")
                news = subset[subset.announcement & (cap | ~subset.capped)]
                comparisons[key] = result(news, ordinary)
                entry = comparisons[key]
                lo, hi = entry["percentile_95_interval_pp"]
                print(f"{key} · {entry['games']} games · "
                      f"{entry['event_alerts']}/{entry['event_days']} vs "
                      f"{entry['placebo_alerts']}/{entry['placebo_days']} · "
                      f"{entry['equal_game_gap_pp']:+.2f} pp [{lo:+.2f}, {hi:+.2f}]")
    return {"bootstrap_draws": DRAWS, "seed_per_group": SEED, "archived": archived,
            "rebuild_differences": differences, "new_same_eligibility": comparisons}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--daily", type=Path, default=HERE / "daily.csv.gz")
    parser.add_argument("--out", type=Path, help="New directory for per-date rows and results")
    args = parser.parse_args()
    daily = pd.read_csv(args.daily, parse_dates=["date"])
    coverage = pd.read_csv(OUTPUTS / "news_coverage.csv", parse_dates=["review_first_date", "review_last_date"])
    coverage = coverage.set_index("appid", verify_integrity=True).sort_index()
    checks = daily.groupby("appid").agg(clean_reviews=("review_count", "sum"), review_first_date=("date", "min"),
                                         review_last_date=("date", "max"))
    pd.testing.assert_frame_equal(checks, coverage[checks.columns], check_dtype=False)
    events = pd.read_csv(OUTPUTS / "event_impact.csv", parse_dates=["event_date"])
    controls = pd.read_csv(OUTPUTS / "false_alert_rate.csv").set_index("appid", verify_integrity=True)
    if len(coverage) != 50 or set(coverage.index) != set(events.appid) or set(coverage.index) != set(controls.index):
        raise ValueError("Expected the same 50 games throughout")
    frame = screen(daily, events)
    results = compare(frame, events, controls, coverage)
    # The film compares pooled recommendation votes, separate from the daily complaint screen.
    center = pd.Timestamp("2020-12-11")
    peer = {}
    for app in (578080, 359550):
        subset = daily[daily.appid == app].set_index("date")
        peer[str(app)] = {}
        for name, start in (("before", center - WEEK), ("after", center + pd.Timedelta(days=1))):
            week = subset.loc[pd.date_range(start, periods=7)]
            peer[str(app)][name] = {"recommended": int(week.recommended_count.sum()),
                                    "reviews": int(week.review_count.sum())}
    results["recommendations_around_2020_12_11"] = peer
    if args.out:
        args.out.mkdir(parents=True)
        frame.to_csv(args.out / "dates.csv.gz", index=False, lineterminator="\n")
        (args.out / "results.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    else:
        if args.daily != HERE / "daily.csv.gz":
            pd.testing.assert_frame_equal(daily, pd.read_csv(HERE / "daily.csv.gz", parse_dates=["date"]))
        expected = pd.read_csv(HERE / "dates.csv.gz", parse_dates=["date"])
        pd.testing.assert_frame_equal(expected, frame, atol=1e-10, rtol=0, check_dtype=False)
        if results != json.loads((HERE / "results.json").read_text(encoding="utf-8")):
            raise ValueError("Grouped results differ")
        print("VERIFIED all archived and new rates, intervals and per-date rows.")


if __name__ == "__main__":
    main()
