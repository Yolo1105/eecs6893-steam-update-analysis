"""Replay a bounded slice of cleaned Steam history through a local Kafka broker."""
import argparse
from collections import Counter
from contextlib import closing
import csv
import json
import math
from pathlib import Path
import sys
import time
import uuid


FIELDS = ("appid", "CAST(review_id AS STRING) AS review_id",
          "unix_micros(created_at) AS created_us", "recommended", "review_date")


def publish(broker, topic, rows, timeout):
    from kafka import KafkaProducer

    producer = KafkaProducer(bootstrap_servers=broker, acks="all", retries=0,
                             max_in_flight_requests_per_connection=1, max_block_ms=10000)
    sent, pending = [], []
    deadline = time.monotonic() + timeout
    try:
        for row in rows:
            if time.monotonic() >= deadline:
                raise TimeoutError("Kafka send timed out")
            payload = json.dumps(dict(appid=row.appid, review_id=row.review_id,
                                      created_us=row.created_us, recommended=row.recommended)).encode()
            sent.append(time.monotonic_ns())
            pending.append(producer.send(topic, value=payload, partition=0))
        for index, future in enumerate(pending):
            if future.get(timeout=max(0, deadline - time.monotonic())).offset != index:
                raise ValueError("Unexpected Kafka review order")
    finally:
        producer.close(timeout=5)
    return sent


def consume(spark, broker, topic, out, batch_size, timeout):
    from pyspark.sql import functions as F

    stream = (spark.readStream.format("kafka").option("kafka.bootstrap.servers", broker)
              .option("subscribe", topic).option("startingOffsets", "earliest")
              .option("maxOffsetsPerTrigger", batch_size).load())
    schema = "appid LONG, review_id STRING, created_us LONG, recommended BOOLEAN"
    reviews = (stream.select("offset", F.from_json(F.col("value").cast("string"), schema).alias("r"))
               .selectExpr("offset", "r.appid", "r.review_id", "r.recommended",
                           "timestamp_micros(r.created_us) AS created_at")
               .withColumn("review_date", F.to_date("created_at")))
    committed = {}

    def save(batch, batch_id):
        batch.write.parquet(str(out / "reviews" / f"batch_id={batch_id}"))
        committed[batch_id] = time.monotonic_ns()

    spark.conf.set("spark.sql.streaming.stopTimeout", "10000")
    query = (reviews.writeStream.foreachBatch(save).trigger(availableNow=True)
             .option("checkpointLocation", str(out / "checkpoint")).start())
    try:
        if not query.awaitTermination(timeout):
            raise TimeoutError("Spark replay timed out")
    finally:
        if query.isActive:
            query.stop()
    return committed


def check_reviews(expected, actual):
    if len(expected) != len(actual):
        raise ValueError("Review count differs from input")
    for offset, (source, saved) in enumerate(zip(expected, actual)):
        if saved.offset != offset or tuple(source) != saved[:len(FIELDS)]:
            raise ValueError(f"Review key, time, order or vote mismatch at offset {offset}")


def save_daily(spark, reviews, source, path):
    from pyspark.sql import functions as F

    daily = (reviews.groupBy("appid", F.col("review_date").alias("date"))
             .agg(F.count("*").alias("review_count"), F.count_if("recommended").alias("recommended_count"))
             .withColumn("recommendation_rate", F.col("recommended_count") / F.col("review_count")))
    daily.write.partitionBy("appid").parquet(str(path))
    total = Counter((row.appid, row.review_date) for row in source)
    yes = Counter((row.appid, row.review_date) for row in source if row.recommended)
    saved = spark.read.parquet(str(path)).collect()
    expected = {key: (count, yes[key], yes[key] / count) for key, count in total.items()}
    observed = {(r.appid, r.date): (r.review_count, r.recommended_count, r.recommendation_rate)
                for r in saved}
    if len(saved) != len(total) or expected != observed:
        raise ValueError("Saved UTC daily table differs from input")
    return len(total)


def measure(timings):
    latency = sorted(done - start for _, _, start, done in timings)
    elapsed = (max(row[3] for row in timings) - timings[0][2]) / 1e9
    if latency[0] < 0 or elapsed <= 0:
        raise ValueError("Invalid replay timing")
    return {"elapsed_seconds": elapsed, "reviews_per_second": len(timings) / elapsed,
            "p95_latency_ms": latency[math.ceil(0.95 * len(latency)) - 1] / 1e6}


def replay(spark, args):
    from kafka.admin import KafkaAdminClient, NewTopic

    topic = "steam-replay-" + uuid.uuid4().hex
    broker = f"127.0.0.1:{args.port}"
    out = Path("data/replays") / topic
    if out.resolve().is_relative_to(args.input.resolve()):
        raise ValueError("Replay output cannot be inside the input")
    source = spark.read.parquet(str(args.input))
    rows = (source.where(source.appid == args.appid).selectExpr(*FIELDS)
            .orderBy("created_us", "review_id").limit(args.limit).collect())
    if not rows:
        raise ValueError("No reviews found for this game")
    if any(None in tuple(r) or not r.review_id.strip() or not isinstance(r.recommended, bool) for r in rows):
        raise ValueError("Replay requires review IDs, UTC timestamps, dates and boolean votes")
    if len({r.review_id for r in rows}) != len(rows):
        raise ValueError("Duplicate input review IDs")

    with closing(KafkaAdminClient(bootstrap_servers=broker, request_timeout_ms=10000)) as admin:
        out.mkdir(parents=True)
        admin.create_topics([NewTopic(topic, num_partitions=1, replication_factor=1)])
        try:
            sent = publish(broker, topic, rows, args.timeout)
            committed = consume(spark, broker, topic, out, args.batch_size, args.timeout)
        finally:
            admin.delete_topics([topic])

    reviews = spark.read.parquet(str(out / "reviews"))
    actual = reviews.selectExpr(*FIELDS, "offset", "batch_id").orderBy("offset").collect()
    check_reviews(rows, actual)
    days = save_daily(spark, reviews, rows, out / "daily")
    timings = [(r.offset, r.batch_id, sent[r.offset], committed[r.batch_id]) for r in actual]
    with (out / "timings.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["offset", "batch_id", "send_ns", "parquet_done_ns"])
        writer.writerows(timings)
    report = {
        "topic": topic, "spark_version": spark.version, "appid": args.appid, "limit": args.limit,
        "reviews": len(rows), "recommended": sum(r.recommended for r in rows), "utc_days": days,
        "first_utc_date": str(rows[0].review_date), "last_utc_date": str(rows[-1].review_date),
        "max_offsets_per_trigger": args.batch_size, "microbatches": len(committed),
        "ordered_review_parity": True, "daily_parity": True, **measure(timings),
        "timing": ("Local monotonic clock from producer.send to successful review Parquet write "
                   "per microbatch. Nearest-rank p95 across reviews. Throughput uses first send "
                   "to last write. Includes Spark query startup after publishing. Excludes "
                   "verification, daily aggregation and dashboard."),
    }
    summary = json.dumps(report, indent=2)
    (out / "metrics.json").write_text(summary + "\n")
    print(f"{out}\n{summary}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("data/parquet/reviews_clean"))
    parser.add_argument("--appid", type=int, default=578080)
    parser.add_argument("--limit", type=int, default=1000, help="earliest reviews (1 to 100000)")
    parser.add_argument("--batch-size", type=int, default=250, help="maximum reviews per microbatch")
    parser.add_argument("--port", type=int, default=9092, help="Kafka port on 127.0.0.1")
    parser.add_argument("--timeout", type=int, default=120, help="seconds each for sending and stream completion")
    args = parser.parse_args()
    if (args.appid < 1 or not 1 <= args.limit <= 100000 or args.batch_size < 1
            or not 1 <= args.port <= 65535 or args.timeout < 1):
        parser.error("Invalid game ID, review limit, batch size, port or timeout")
    try:
        from reviews import spark_session
        spark = spark_session("Steam historical review replay")
        try:
            replay(spark, args)
        finally:
            spark.stop()
    except Exception as exc:
        sys.exit(f"Replay failed ({exc}). Saved batch results remain in outputs/RUN_REPORT.md. "
                 "Retry with a fresh run.")


if __name__ == "__main__":
    main()
