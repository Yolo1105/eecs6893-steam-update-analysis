"""Apply five transparent weak supervision rules to cleaned reviews."""
import argparse
from pathlib import Path

from pyspark.sql import functions as F
from reviews import spark_session

TOPICS = {
    "performance": ("fps", "lag", "stutter", "frame", "optimization", "optimized", "crash", "crashes", "freeze", "loading"),
    "bugs": ("bug", "bugs", "glitch", "broken", "error", "disconnect", "cheater", "hacker", "exploit"),
    "balance": ("balance", "nerf", "buff", "overpowered", "op", "unfair", "matchmaking", "rank"),
    "content": ("content", "map", "maps", "mode", "dlc", "boring", "repetitive", "grind"),
    "price": ("price", "expensive", "money", "pay", "p2w", "pay to win", "microtransaction", "skins", "loot box", "refund"),
}
NEGATIVE = ("not", "never", "worst", "terrible", "unplayable")


def stable_id(df):
    # This is clean.py's fallback identity for rows without a source review_id.
    fallback = F.sha2(F.to_json(F.struct("reviewer_id", "created_at", "review", "recommended")), 256)
    return F.coalesce(F.col("review_id"), fallback)


def hits(tokens, terms):
    return F.lit(False) | F.lit(False) if not terms else F.lit(False) | F.reduce(
        F.array(*[F.lit(" " + term + " ") for term in terms]), F.lit(False),
        lambda state, term: state | (F.instr(tokens, term) > 0))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="data/parquet/reviews_clean")
    parser.add_argument("--output", default="data/parquet/weak_labels")
    parser.add_argument("--stats", type=Path, default=Path("outputs/weak_label_stats.md"))
    args = parser.parse_args()
    spark = spark_session("Steam weak labels")
    try:
        reviews = spark.read.parquet(args.input)
        tokens = F.concat(F.lit(" "), F.regexp_replace(F.lower(F.col("review")), "[^a-z0-9]+", " "), F.lit(" "))
        labels = reviews.select("appid", stable_id(reviews).alias("review_id"),
                                F.col("review_date").alias("date"), "recommended", "review", tokens.alias("_tokens"))
        for name, terms in TOPICS.items():
            labels = labels.withColumn(f"t_{name}", hits(F.col("_tokens"), terms).cast("int"))
        any_topic = F.greatest(*[F.col(f"t_{name}") for name in TOPICS]) > 0
        neg = hits(F.col("_tokens"), NEGATIVE)
        labels = labels.withColumn("complaint", (F.coalesce(F.col("recommended") == False, F.lit(False)) | (any_topic & neg)).cast("int")).drop("_tokens")
        labels.write.mode("overwrite").partitionBy("appid").parquet(args.output)
        df = spark.read.parquet(args.output)
        cols = [F.count("*").alias("n"), F.avg("complaint").alias("complaint_rate")]
        cols += [F.avg(f"t_{t}").alias(t) for t in TOPICS]
        cols += [F.avg((F.col(f"t_{a}") * F.col(f"t_{b}")).cast("double")).alias(f"{a}_{b}")
                 for a in TOPICS for b in TOPICS]
        result = df.agg(*cols).first().asDict()
        names = list(TOPICS)
        lines = ["# Weak label statistics", "", f"- Reviews: {result['n']:,}",
                 f"- Complaint rate: {result['complaint_rate']:.2%}", "",
                 "| Topic | Hit rate |", "| --- | ---: |"]
        lines += [f"| {t} | {result[t]:.2%} |" for t in names]
        lines += ["", "## Topic co-occurrence (fraction of all reviews)", "",
                  "| Topic | " + " | ".join(names) + " |",
                  "| --- | " + " | ".join(["---:"] * 5) + " |"]
        lines += ["| " + a + " | " + " | ".join(f"{result[f'{a}_{b}']:.2%}" for b in names) + " |"
                  for a in names]
        args.stats.parent.mkdir(parents=True, exist_ok=True)
        args.stats.write_text("\n".join(lines) + "\n", encoding="utf-8")
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
