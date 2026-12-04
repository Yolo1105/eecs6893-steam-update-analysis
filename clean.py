import argparse
from pathlib import Path

from pyspark.sql import Window, functions as F

from reviews import spark_session


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="data/parquet/reviews")
    parser.add_argument("--output", default="data/parquet/reviews_clean")
    args = parser.parse_args()
    source, target = Path(args.input).resolve(), Path(args.output).resolve()
    if target.is_relative_to(source) or source.is_relative_to(target):
        parser.error("Input and output must be separate directories.")

    spark = spark_session("Steam review cleaning")
    try:
        df = spark.read.parquet(args.input)
        words = F.size(F.split(F.trim(F.regexp_replace("review", r"(?U)\s+", " ")), " "))
        eligible = df.where((F.col("language") == "english") & (words >= 3))
        fallback = F.sha2(F.to_json(F.struct("reviewer_id", "created_at", "review", "recommended")), 256)
        identity = F.when(F.col("review_id").isNotNull(), F.concat(F.lit("id:"), "review_id")).otherwise(fallback)
        # Keep the most recently updated eligible version, with a stable tie breaker.
        source_columns = [F.col("`" + name.replace("`", "``") + "`") for name in sorted(eligible.columns)]
        row_hash = F.sha2(F.to_json(F.struct(*source_columns)), 256)
        updated = (F.expr("try_cast(timestamp_updated as double)").desc_nulls_last()
                   if "timestamp_updated" in eligible.columns else F.col("created_at").desc_nulls_last())
        order = Window.partitionBy("appid", identity).orderBy(updated, row_hash)
        cleaned = (eligible.withColumn("_rank", F.row_number().over(order)).where("_rank = 1")
                   .drop("_rank").withColumn("review_date", F.to_date("created_at")))
        cleaned.repartition("appid").write.mode("overwrite").partitionBy("appid").parquet(args.output)
        print(f"Cleaned rows = {spark.read.parquet(args.output).count()}", flush=True)
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
