"""Aggregate cleaned reviews by game and UTC review date."""
import argparse

from pyspark.sql import functions as F
from reviews import spark_session


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="data/parquet/reviews_clean")
    parser.add_argument("--output", default="data/parquet/daily")
    args = parser.parse_args()
    spark = spark_session("Steam daily reviews")
    try:
        daily = (spark.read.parquet(args.input).where(F.col("review_date").isNotNull())
                 .groupBy("appid", F.col("review_date").alias("date"))
                 .agg(F.count("*").alias("review_count"),
                      F.count_if(F.col("recommended") == True).alias("recommended_count")))
        daily = daily.withColumn("recommendation_rate", F.col("recommended_count") / F.col("review_count"))
        daily.write.mode("overwrite").partitionBy("appid").parquet(args.output)
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
