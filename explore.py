import argparse
import json
from pathlib import Path

from pyspark import StorageLevel
from pyspark.sql import functions as F

from reviews import normalize, read_reviews, spark_session


def percentage(numerator, denominator):
    return f"{numerator / denominator:.2%}" if denominator else "N/A"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input")
    parser.add_argument("--parquet", default="data/parquet/reviews")
    parser.add_argument("--outputs", type=Path, default=Path("outputs"))
    args = parser.parse_args()
    manifest_path = Path("data/raw/source.json")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    args.input = args.input or manifest.get("input", "data/raw")
    source, target = Path(args.input).resolve(), Path(args.parquet).resolve()
    if target.is_relative_to(source) or source.is_relative_to(target):
        parser.error("Input and output must be separate directories.")
    using_manifest = manifest and source == Path(manifest["input"]).resolve()

    spark = spark_session("Steam review exploration")
    try:
        raw = read_reviews(spark, args.input)
        raw.printSchema()
        df = normalize(raw).persist(StorageLevel.DISK_ONLY)
        total = df.count()
        count_line = f"df.count() = {total}"
        print(count_line, flush=True)

        appid = F.when(F.col("appid") > 0, F.col("appid"))
        summary = df.agg(
            F.countDistinct(appid).alias("games"),
            F.count(appid).alias("valid_appids"),
            F.min("created_at").cast("string").alias("first"),
            F.max("created_at").cast("string").alias("last"),
            F.count("created_at").alias("dated"),
            F.count_if(F.col("language") == "english").alias("english"),
            F.count_if(F.col("recommended")).alias("positive"),
            F.count_if(~F.col("recommended")).alias("negative"),
        ).first()
        votes = summary.positive + summary.negative
        top = (df.where("appid > 0").groupBy("appid").count()
               .orderBy(F.desc("count"), "appid").limit(50).collect())

        args.outputs.mkdir(parents=True, exist_ok=True)
        (args.outputs / "count.txt").write_text(count_line + "\n", encoding="utf-8")
        (args.outputs / "top50_appids.txt").write_text(
            "".join(f"{row.appid}\n" for row in top), encoding="utf-8")
        lines = [
            "# Steam 评论初步统计", "", f"- 输入路径 `{args.input}`",
            f"- 总评论数 {total:,}",
            f"- 游戏数 {summary.games:,}（有效 appid）",
            f"- 缺失或无效 appid 的评论 {total - summary.valid_appids:,}",
            f"- 最早评论时间（UTC） {summary.first or 'N/A'}",
            f"- 最晚评论时间（UTC） {summary.last or 'N/A'}",
            f"- 无法解析时间的评论 {total - summary.dated:,}",
            f"- 英文评论 {summary.english:,} / {total:,}（{percentage(summary.english, total)}）",
            f"- 推荐 {summary.positive:,} / {votes:,}（{percentage(summary.positive, votes)}）",
            f"- 不推荐 {summary.negative:,} / {votes:,}（{percentage(summary.negative, votes)}）",
            f"- 缺失或无效推荐值 {total - votes:,}",
            "", "## 评论数前 20 的游戏", "", "| appid | 评论数 |", "| ---: | ---: |",
            *(f"| {row.appid} | {row['count']:,} |" for row in top[:20]),
        ]
        if using_manifest:
            lines[2:2] = [
                f"- Kaggle 数据集 `{manifest['dataset']}`",
                f"- 原始数据大小 {manifest['raw_disk_bytes']:,} 字节",
            ]
        (args.outputs / "stats.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
        df.repartition("appid").write.mode("overwrite").partitionBy("appid").parquet(args.parquet)
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
