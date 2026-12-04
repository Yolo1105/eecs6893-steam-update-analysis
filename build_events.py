"""Merge first-party Steam announcements by game and UTC publication day."""
import argparse
import json
from collections import defaultdict
from datetime import date
from pathlib import Path

from fetch_news import ANNOUNCEMENT_FEEDS
from reviews import spark_session
from pyspark.sql import types as T


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=Path("data/news"))
    parser.add_argument("--output", default="data/parquet/events")
    args = parser.parse_args()
    grouped = defaultdict(list)
    for path in sorted(args.input.glob("*.json")):
        appid = int(path.stem)
        for item in json.loads(path.read_text(encoding="utf-8")):
            if item.get("feed") in ANNOUNCEMENT_FEEDS:
                grouped[(appid, item["date"])].append(item)
    records = []
    for (appid, day), items in sorted(grouped.items()):
        items.sort(key=lambda item: str(item.get("gid", "")))
        records.append((appid, ";".join(str(i["gid"]) for i in items), date.fromisoformat(day),
                        "; ".join(dict.fromkeys(i["title"] for i in items)),
                        ";".join(dict.fromkeys(i.get("url") or "" for i in items))))
    schema = T.StructType([T.StructField("appid", T.LongType(), False),
        T.StructField("event_id", T.StringType(), False),
        T.StructField("event_date", T.DateType(), False),
        T.StructField("title", T.StringType(), False),
        T.StructField("url", T.StringType(), False)])
    spark = spark_session("Steam events")
    try:
        spark.createDataFrame(records, schema).write.mode("overwrite").parquet(args.output)
        print(f"Events = {spark.read.parquet(args.output).count()}", flush=True)
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
