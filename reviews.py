"""Shared Spark readers and normalized Steam review fields."""
import re
from pathlib import Path

from pyspark.sql import SparkSession, functions as F


def spark_session(name):
    return (SparkSession.builder.appName(name)
            .config("spark.sql.session.timeZone", "UTC").getOrCreate())


def review_files(path, extension):
    if path.is_file():
        return [path] if path.suffix.lower() == extension else []
    return sorted(p for p in path.rglob(f"*{extension}") if p.is_file())


def read_reviews(spark, path):
    path = Path(path)
    parquet = review_files(path, ".parquet")
    csv = review_files(path, ".csv")
    if parquet and csv:
        raise ValueError("Input contains both CSV and Parquet. Select one representation with --input.")
    if parquet:
        if path.is_dir() and any(p.parent.name.startswith("appid=") for p in parquet):
            return spark.read.option("basePath", str(path)).parquet(*(str(p) for p in parquet))
        return spark.read.parquet(*(str(p) for p in parquet))
    if csv:
        return (spark.read.options(header=True, multiLine=True, escape='"', enforceSchema=True)
                .csv([str(p) for p in csv]))
    raise FileNotFoundError(f"No CSV or Parquet files at {path}")


def normalize(df):
    aliases = {
        "appid": ("appid", "steam_appid", "game_id"),
        "language": ("language", "lang", "review_language"),
        "review": ("review", "review_text", "text", "content"),
        "review_id": ("recommendationid", "review_id", "id"),
        "reviewer_id": ("author.steamid", "steamid", "author_steamid", "user_id"),
        "created_at": ("timestamp_created", "created_at", "created", "timestamp", "date"),
        "recommended": ("voted_up", "recommended", "is_recommended", "recommendation"),
    }
    key = lambda name: re.sub(r"[^a-z0-9]", "", name.lower())
    columns = {key(c): F.col("`" + c.replace("`", "``") + "`") for c in df.columns}
    if "author" in df.columns and hasattr(df.schema["author"].dataType, "fieldNames"):
        if "steamid" in df.schema["author"].dataType.fieldNames():
            columns["authorsteamid"] = F.col("author.steamid")
    selected = {}
    for name, candidates in aliases.items():
        match = next((columns[key(c)] for c in candidates if key(c) in columns), None)
        if match is None and name not in {"review_id", "reviewer_id"}:
            raise ValueError(f"Missing {name}. Expected one of {candidates}. Found {df.columns}")
        selected[name] = match if match is not None else F.lit(None).cast("string")

    raw_time = F.trim(selected["created_at"].cast("string"))
    epoch = F.when(raw_time.rlike(r"^-?\d{9,10}(\.\d+)?$"), raw_time.cast("double"))
    millis = F.when(raw_time.rlike(r"^-?\d{12,13}$"), raw_time.cast("double") / 1000)
    created_at = F.coalesce(F.timestamp_seconds(F.coalesce(epoch, millis)), F.try_to_timestamp(raw_time))
    vote = F.lower(F.trim(selected["recommended"].cast("string")))
    language = F.lower(F.trim(selected["language"].cast("string")))
    selected.update(
        appid=F.trim(selected["appid"].cast("string")).try_cast("long"),
        language=F.when(language.isin("english", "en", "en-us", "en-gb"), "english").otherwise(language),
        review=selected["review"].cast("string"),
        review_id=F.nullif(F.trim(selected["review_id"].cast("string")), F.lit("")),
        reviewer_id=F.nullif(F.trim(selected["reviewer_id"].cast("string")), F.lit("")),
        created_at=created_at,
        recommended=F.when(vote.isin("true", "1", "1.0", "yes", "recommended"), True)
        .when(vote.isin("false", "0", "0.0", "no", "not recommended"), False),
    )
    # Keep source fields that do not collide with normalized names.
    return df.select(*(F.col("`" + c.replace("`", "``") + "`") for c in df.columns
                       if c.lower() not in selected),
                     *(column.alias(name) for name, column in selected.items()))
