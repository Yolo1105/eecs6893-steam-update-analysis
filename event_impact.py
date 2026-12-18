"""Compare seven-day topic complaint windows around announcements and placebo days."""
import argparse
import csv
import json
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ttest_ind

TOPICS = ("overall", "performance", "bugs", "balance", "content", "price")
PUBG_DATES = ("2020-11-25", "2020-12-11")
MIN_REVIEWS = 30


def evaluate(appid, day, days):
    before = [days.get(day - timedelta(days=i)) for i in range(7, 0, -1)]
    after = [days.get(day + timedelta(days=i)) for i in range(1, 8)]
    before = [row for row in before if row is not None]
    after = [row for row in after if row is not None]
    n_before = sum(row["review_count"] for row in before)
    n_after = sum(row["review_count"] for row in after)
    result = {"appid": appid, "event_date": day.isoformat(),
              "before_reviews": n_before, "after_reviews": n_after,
              "before_observed_days": len(before), "after_observed_days": len(after),
              "min_reviews_per_side": MIN_REVIEWS,
              "before_volume_met": n_before >= MIN_REVIEWS, "after_volume_met": n_after >= MIN_REVIEWS,
              "insufficient": min(n_before, n_after) < MIN_REVIEWS}
    flags = []
    for topic in TOPICS:
        key = "complaint_rate" if topic == "overall" else f"rate_{topic}"
        pre = [row[key] for row in before]
        post = [row[key] for row in after]
        pre_mean = float(np.mean(pre)) if pre else None
        post_mean = float(np.mean(post)) if post else None
        delta = 100 * (post_mean - pre_mean) if pre and post else None
        p = float(ttest_ind(pre, post, equal_var=False).pvalue) if len(pre) >= 2 and len(post) >= 2 else None
        if p is not None and not np.isfinite(p):
            p = None
        flagged = bool(not result["insufficient"] and p is not None and p < .05 and abs(delta) >= 5)
        result.update({f"before_{topic}": pre_mean, f"after_{topic}": post_mean,
                       f"delta_{topic}_pp": delta, f"p_{topic}": p,
                       f"flagged_{topic}": flagged})
        flags.append(flagged)
    result["flagged"] = any(flags)
    result["valid_tests"] = sum(result[f"p_{topic}"] is not None for topic in TOPICS)
    result["testable"] = not result["insufficient"] and result["valid_tests"] > 0
    return result


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--events", default="data/parquet/events")
    parser.add_argument("--input", default="data/parquet/daily_topics")
    parser.add_argument("--daily", default="data/parquet/daily")
    parser.add_argument("--output", default="data/parquet/event_impact")
    parser.add_argument("--csv", type=Path, default=Path("outputs/event_impact.csv"))
    parser.add_argument("--false-alerts", type=Path, default=Path("outputs/false_alert_rate.csv"))
    parser.add_argument("--control-dates", type=Path, default=Path("outputs/control_dates.csv"),
                        help="individual sampled dates and window diagnostics for this run")
    parser.add_argument("--summary", type=Path, default=Path("outputs/event_impact.md"))
    parser.add_argument("--pubg", type=Path, default=Path("outputs/pubg_two_events.json"))
    args = parser.parse_args()
    events = pd.read_parquet(args.events)
    topic_days = pd.read_parquet(args.input)
    topic_days["date"] = pd.to_datetime(topic_days["date"]).dt.date
    daily = {int(appid): {r.date: r._asdict() for r in group.itertuples(index=False)}
             for appid, group in topic_days.groupby("appid", sort=False)}
    with open("outputs/news_coverage.csv", encoding="utf-8") as stream:
        names = {int(row["appid"]): row["game_name"] for row in csv.DictReader(stream)}
    impacts = []
    event_dates = {}
    for row in events.itertuples(index=False):
        appid, day = int(row.appid), row.event_date
        event_dates.setdefault(appid, set()).add(day)
        result = evaluate(appid, day, daily.get(appid, {}))
        window_fields = list(result)
        result.update({"event_id": row.event_id, "title": row.title, "url": row.url,
                       "game_name": names.get(appid, "")})
        impacts.append(result)
    impacts.sort(key=lambda r: abs(r["delta_overall_pp"] or 0), reverse=True)
    write_csv(args.csv, impacts)
    Path(args.output).mkdir(parents=True, exist_ok=True)
    pd.DataFrame(impacts).to_parquet(Path(args.output) / "part-0000.parquet", index=False)

    rng = np.random.default_rng(42)
    false_rows = []
    control_dates = []
    for appid in sorted(names):
        days = daily.get(appid, {})
        if days:
            lower, upper = min(days) + timedelta(days=7), max(days) - timedelta(days=7)
            # A new sample must be reproducible even if Parquet partitions arrive in a different order.
            candidates = [day for day in sorted(days) if lower <= day <= upper and
                          all(abs((day - event).days) > 7 for event in event_dates.get(appid, ()))]
            chosen = rng.choice(candidates, size=min(50, len(candidates)), replace=False) if candidates else []
            placebo = [evaluate(appid, day, days) for day in chosen]
            control_dates.extend(placebo)
        else:
            placebo = []
        false_rows.append({"appid": appid, "game_name": names[appid],
                           "sampled_days": len(placebo),
                           "flagged_days": sum(row["flagged"] for row in placebo),
                           "false_alert_rate": sum(row["flagged"] for row in placebo) / len(placebo) if placebo else None})
    write_csv(args.false_alerts, false_rows)
    args.control_dates.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(control_dates, columns=window_fields).rename(
        columns={"event_date": "control_date"}).to_csv(args.control_dates, index=False)
    rates = [r["false_alert_rate"] for r in false_rows if r["false_alert_rate"] is not None]
    avg_false = float(np.mean(rates)) if rates else None

    pubg = []
    recommendations = pd.read_parquet(args.daily, filters=[("appid", "=", 578080)])
    recommendations["date"] = pd.to_datetime(recommendations["date"]).dt.date
    recommendation_days = {r.date: r for r in recommendations.itertuples(index=False)}
    for day_text in PUBG_DATES:
        match = next((r for r in impacts if r["appid"] == 578080 and r["event_date"] == day_text), None)
        if match is None:
            raise ValueError(f"PUBG event missing: {day_text}")
        day = pd.Timestamp(day_text).date()
        pre = [recommendation_days.get(day - timedelta(days=i)) for i in range(7, 0, -1)]
        post = [recommendation_days.get(day + timedelta(days=i)) for i in range(1, 8)]
        pre = [r for r in pre if r is not None]
        post = [r for r in post if r is not None]
        pre_rate = sum(r.recommended_count for r in pre) / sum(r.review_count for r in pre)
        post_rate = sum(r.recommended_count for r in post) / sum(r.review_count for r in post)
        pubg.append({"appid": 578080, "event_date": day_text, "title": match["title"],
                     "before_reviews": match["before_reviews"], "after_reviews": match["after_reviews"],
                     "recommendation_before": pre_rate, "recommendation_after": post_rate,
                     "recommendation_delta_pp": 100 * (post_rate - pre_rate),
                     "complaint_before": match["before_overall"], "complaint_after": match["after_overall"],
                     "complaint_delta_pp": match["delta_overall_pp"],
                     "topics": {t: {"before": match[f"before_{t}"], "after": match[f"after_{t}"],
                                    "delta_pp": match[f"delta_{t}_pp"]} for t in TOPICS[1:]}})
    args.pubg.write_text(json.dumps(pubg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    lines = ["# Event impact", "", f"- Events: {len(impacts):,}.",
             f"- Flagged events: {sum(r['flagged'] for r in impacts):,}.",
             f"- Mean per-game false alert rate: {avg_false:.2%}." if avg_false is not None else "- Mean false alert rate: N/A.",
             "- Difference is after minus before, in percentage points; Welch tests use daily rates.", ""]
    cases = []
    for row in pubg:
        delta = row["complaint_delta_pp"]
        complaint = f"{delta:+.2f} points" if delta is not None else "unavailable"
        cases.append(f"Around {row['event_date']}, the change in PUBG recommendation share was "
                     f"{row['recommendation_delta_pp']:+.2f} percentage points and the change in the overall complaint rate was {complaint}.")
    lines[2:2] = [
        " ".join(cases) + " Recommendation shares pool each week's votes. Complaint rates average the daily shares. Every downvote counts as a complaint. "
        "A recommending review also counts when it contains both a topic keyword and a negative keyword. [Both PUBG windows](pubg_two_events.json)",
        "",
    ]
    for topic in TOPICS:
        ranked = sorted((r for r in impacts if r[f"flagged_{topic}"]),
                        key=lambda r: abs(r[f"delta_{topic}_pp"]), reverse=True)[:10]
        lines += [f"## {topic}: top flagged events", "",
                  "| AppID | Game | Date | Delta (pp) |", "| ---: | --- | --- | ---: |"]
        lines += [f"| {r['appid']} | {r['game_name']} | {r['event_date']} | {r[f'delta_{topic}_pp']:+.1f} |" for r in ranked]
        lines.append("")
    args.summary.write_text("\n".join(lines), encoding="utf-8")
    print(f"Events={len(impacts)} flagged={sum(r['flagged'] for r in impacts)} mean_false={avg_false}", flush=True)


if __name__ == "__main__":
    main()
