"""Compare eligible announcement and ordinary dates by game, calendar month and review volume."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
WEEKS = ["before_reviews", "after_reviews"]
MONTH = ["appid", "month"]
SEED, DRAWS = 42, 20_000


def summarize(events, controls, all_rates, scale, *, monthly=False, paired=False):
    if events.empty or controls.empty:
        raise ValueError("No comparable dates")
    event_rate = events.groupby("appid", sort=True).alert_30.mean()
    if monthly:
        # Each event gets its own month's mean, even when several events share that month.
        means = controls.groupby(MONTH).alert_30.mean().rename("ordinary_rate")
        control_rate = events.join(means, on=MONTH).groupby("appid").ordinary_rate.mean()
    else:
        control_rate = controls.groupby("appid").alert_30.mean()
    if not event_rate.index.equals(control_rate.index):
        raise ValueError("Both groups must cover the same games")
    gap = 100 * (event_rate - control_rate)
    draws = np.random.default_rng(SEED).choice(gap.to_numpy(), (DRAWS, len(gap)), replace=True)
    result = {
        "games": len(gap),
        "event_days": len(events), "event_alerts": int(events.alert_30.sum()),
        "ordinary_days": len(controls), "ordinary_alerts": int(controls.alert_30.sum()),
        "distinct_ordinary_days": controls.index.nunique(),
        "equal_game_event_pct": round(100 * event_rate.mean(), 6),
        "equal_game_ordinary_pct": round(100 * control_rate.mean(), 6),
        "equal_game_gap_pp": round(gap.mean(), 6),
        "percentile_95_interval_pp": np.percentile(draws.mean(axis=1), [2.5, 97.5]).round(6).tolist(),
        "same_events_all_months_gap_pp": round(100 * (event_rate - all_rates.loc[event_rate.index]).mean(), 6),
    }
    for week in WEEKS:
        x, y = events[week].to_numpy(), controls[week].to_numpy()
        info = {"medians": [np.median(x), np.median(y)],
                "log_smd": round((np.log(x).mean() - np.log(y).mean()) / scale[week], 6)}
        if paired:
            info["median_mismatch_pct"] = round(100 * np.median(abs(x - y) / np.minimum(x, y)), 6)
        result[week] = info
    result["combined_medians"] = [group[WEEKS].sum(axis=1).median() for group in (events, controls)]
    return result


def compare():
    flags = ["announcement", "in_range", "eligible_30", "alert_30"]
    columns = ["appid", "date", "center_reviews", "nearby_dates", "valid_tests", *flags, *WEEKS]
    dates = pd.read_csv(HERE / "dates.csv.gz", usecols=columns, parse_dates=["date"])
    if dates.isna().any().any() or dates.duplicated(["appid", "date"]).any() or len(dates) != 67_787:
        raise ValueError("Missing values, duplicate dates or incomplete date table")
    if not (dates[flags].dtypes == bool).all():
        raise ValueError("Invalid date flags")
    eligible = dates.in_range & (dates.center_reviews > 0) & (dates[WEEKS].min(axis=1) >= 30) & (dates.valid_tests > 0)
    if not eligible.equals(dates.eligible_30) or (dates.loc[~dates.announcement, "nearby_dates"] != 0).any():
        raise ValueError("Inconsistent eligibility or ordinary dates near news")
    dates["month"] = dates.date.dt.to_period("M")
    events, controls = dates[eligible & dates.announcement], dates[eligible & ~dates.announcement]
    all_rates = controls.groupby("appid").alert_30.mean()
    scale = np.log(events[WEEKS]).std()
    results = {"all": summarize(events, controls, all_rates, scale)}

    # Form candidate pairs without alert flags. Preserve row IDs to recover both outcomes later.
    keys = [*MONTH, "date", *WEEKS]
    pairs = events[keys].reset_index(names="event").merge(
        controls[keys].reset_index(names="control"), on=MONTH, suffixes=("", "_ordinary"))
    results["month"] = summarize(events.loc[pairs.event.unique()], controls.loc[pairs.control.unique()],
                                 all_rates, scale, monthly=True)
    pairs = pairs[(pairs.date - pairs.date_ordinary).abs() >= pd.Timedelta(days=15)].copy()
    results["month"]["events_with_nonoverlapping_control"] = pairs.event.nunique()
    for week in WEEKS:
        a, b = pairs[week], pairs[week + "_ordinary"]
        pairs[week + "_ratio"] = np.maximum(a, b) / np.minimum(a, b)
    pairs = pairs.sort_values(["before_reviews_ratio", "date_ordinary"])
    for name, limit in [("before_120", 1.20), ("before_110", 1.10), ("both_120", 1.20)]:
        candidates = pairs[pairs.before_reviews_ratio <= limit]
        if name == "both_120":
            candidates = candidates[candidates.after_reviews_ratio <= limit]
        chosen = candidates.drop_duplicates("event")
        results[name] = summarize(events.loc[chosen.event], controls.loc[chosen.control],
                                  all_rates, scale, paired=True)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="Replace the saved results with a new calculation")
    args = parser.parse_args()
    results = compare()
    output = HERE / "matching.json"
    if args.write:
        output.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    elif results != json.loads(output.read_text(encoding="utf-8")):
        raise ValueError("Date comparisons differ from matching.json")
    for name, row in results.items():
        lo, hi = row["percentile_95_interval_pp"]
        print(f"{name} · {row['games']} games · {row['event_days']} events · "
              f"{row['equal_game_gap_pp']:+.2f} pp [{lo:+.2f}, {hi:+.2f}]")
    print("Wrote matching.json" if args.write else "VERIFIED date comparisons and volume diagnostics.")
