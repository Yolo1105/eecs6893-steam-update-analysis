"""Plot daily recommendation share and Steam announcement dates."""
import argparse
from datetime import date
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from pyspark.sql import functions as F

from fetch_news import ANNOUNCEMENT_FEEDS
from reviews import spark_session


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="data/parquet/reviews_clean")
    parser.add_argument("--appids-file", type=Path, default=Path("outputs/top50_appids.txt"))
    parser.add_argument("--news", type=Path, default=Path("data/news"))
    parser.add_argument("--output", type=Path, default=Path("outputs/sample_timeline.png"))
    args = parser.parse_args()

    ids = args.appids_file.read_text(encoding="utf-8").split()
    if not ids:
        parser.error("The top-app list is empty.")
    appid = int(ids[0])
    news = json.loads((args.news / f"{appid}.json").read_text(encoding="utf-8"))

    spark = spark_session("Steam recommendation timeline")
    try:
        daily = (spark.read.parquet(args.input)
                 .where((F.col("appid") == appid) & F.col("review_date").isNotNull()
                        & F.col("recommended").isNotNull())
                 .groupBy("review_date")
                 .agg(F.avg(F.col("recommended").cast("double")).alias("share"),
                      F.count("*").alias("reviews"))
                 .orderBy("review_date").collect())
    finally:
        spark.stop()
    if not daily:
        parser.error(f"No dated reviews with known votes for app {appid}.")

    dates = [row.review_date for row in daily]
    # Use Steam feed identity because first-party announcements may have external URLs.
    events = sorted({date.fromisoformat(item["date"]) for item in news
                     if item["feed"] in ANNOUNCEMENT_FEEDS})
    overlap = [event for event in events if dates[0] <= event <= dates[-1]]

    fig, (ax, volume) = plt.subplots(2, 1, sharex=True, figsize=(12, 6),
                                    gridspec_kw={"height_ratios": [3, 1]}, layout="constrained")
    ax.plot(dates, [row.share for row in daily], color="#165a91", linewidth=1, marker=".", markersize=2)
    for index, event in enumerate(overlap):
        ax.axvline(event, color="#d87421", linewidth=0.8, alpha=0.45,
                   label="Steam update / announcement" if index == 0 else None)
    ax.set(title=f"Steam app {appid} | Daily recommendation share",
           ylabel="Recommended", ylim=(0, 1.03))
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.grid(axis="y", alpha=0.25)
    if overlap:
        ax.legend(loc="lower right")
    else:
        ax.text(0.02, 0.06, "No fetched announcement dates overlap the review period.",
                transform=ax.transAxes)
    volume.bar(dates, [row.reviews for row in daily], color="#76a1bd", width=1)
    volume.set(xlabel="Review date (UTC)", ylabel="Reviews")
    locator = mdates.AutoDateLocator()
    volume.xaxis.set_major_locator(locator)
    volume.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=160)
    plt.close(fig)
    print(f"App {appid}: {len(daily)} review days; {len(overlap)} of {len(events)} announcement days overlap.")


if __name__ == "__main__":
    main()
