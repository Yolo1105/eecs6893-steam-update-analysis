"""Audit first-party Steam announcement coverage for the top 50 games."""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path

from fetch_news import ANNOUNCEMENT_FEEDS
from reviews import spark_session
from pyspark.sql import functions as F


def names_for(ids, path):
    names = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            appid = row.get("AppID")
            if appid and appid.isdigit() and int(appid) in ids:
                names[int(appid)] = row.get("Name", "")
    return names


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="data/parquet/reviews_clean")
    parser.add_argument("--output", type=Path, default=Path("outputs/news_coverage.csv"))
    parser.add_argument("--news", type=Path, default=Path("data/news"))
    parser.add_argument("--meta", type=Path, default=Path("data/meta/games.csv"))
    parser.add_argument("--appids", type=Path, default=Path("outputs/top50_appids.txt"))
    parser.add_argument("--summary", type=Path, default=Path("outputs/news_coverage.md"))
    args = parser.parse_args()
    ids = [int(s) for s in args.appids.read_text().split()]
    if len(ids) != 50 or len(set(ids)) != 50:
        raise ValueError("Expected exactly 50 unique appids")
    names = names_for(set(ids), args.meta)
    spark = spark_session("Steam announcement coverage")
    try:
        rows = (spark.read.parquet(args.input).where(F.col("appid").isin(ids))
                .groupBy("appid").agg(F.count("*").alias("reviews"),
                F.min("review_date").alias("first_date"),
                F.max("review_date").alias("last_date")).collect())
    finally:
        spark.stop()
    stats = {r.appid: r for r in rows}
    records = []
    for appid in ids:
        row = stats.get(appid)
        first = row.first_date.isoformat() if row and row.first_date else ""
        last = row.last_date.isoformat() if row and row.last_date else ""
        news = json.loads((args.news / f"{appid}.json").read_text(encoding="utf-8"))
        official = [n for n in news if n.get("feed") in ANNOUNCEMENT_FEEDS]
        counts = Counter(n.get("feed", "") for n in official)
        records.append({"appid": appid, "game_name": names.get(appid, ""),
                        "clean_reviews": row.reviews if row else 0,
                        "review_first_date": first, "review_last_date": last,
                        "news_count": len(official),
                        "news_in_review_range": sum(bool(first and first <= n.get("date", "") <= last) for n in official),
                        "news_type_distribution": json.dumps(counts, sort_keys=True)})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    ranked = sorted(records, key=lambda r: (r["news_in_review_range"], r["news_count"]))
    fmt = lambda r: f"{r['game_name'] or r['appid']} ({r['appid']}, {r['news_in_review_range']})"
    args.summary.write_text("# 公告覆盖度\n\n"
                            f"- 游戏数：{len(records)}；官方公告总数：{sum(r['news_count'] for r in records)}。\n"
                            f"- 评论期内公告最多：{', '.join(map(fmt, ranked[-3:][::-1]))}。\n"
                            f"- 评论期内公告最少：{', '.join(map(fmt, ranked[:3]))}。\n",
                            encoding="utf-8")


if __name__ == "__main__":
    main()
