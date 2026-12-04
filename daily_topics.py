"""Aggregate complaint theme probabilities by game and UTC review date."""
import argparse

from pyspark.sql import functions as F
from reviews import spark_session

TOPICS = ("performance", "bugs", "balance", "content", "price")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="data/parquet/topic_scores")
    parser.add_argument("--output", default="data/parquet/daily_topics")
    args = parser.parse_args()
    spark = spark_session("Steam daily topic complaints")
    try:
        df = spark.read.parquet(args.input).where(F.col("date").isNotNull())
        aggs = [F.count("*").alias("review_count"),
                F.count_if(F.col("complaint")).alias("complaint_count")]
        aggs += [F.count_if(F.col("complaint") & (F.col(f"p_{t}") > 0.5)).alias(f"n_{t}") for t in TOPICS]
        daily = df.groupBy("appid", "date").agg(*aggs)
        daily = daily.withColumn("complaint_rate", F.col("complaint_count") / F.col("review_count"))
        for topic in TOPICS:
            daily = daily.withColumn(f"rate_{topic}", F.col(f"n_{topic}") / F.col("review_count")).drop(f"n_{topic}")
        daily.write.mode("overwrite").partitionBy("appid").parquet(args.output)
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
