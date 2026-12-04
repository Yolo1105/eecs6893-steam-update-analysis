"""Build a GraphFrame and rank top-50 games by tag/reviewer Jaccard similarity."""
import argparse
import csv
from itertools import combinations
from pathlib import Path

from graphframes import GraphFrame
from pyspark import StorageLevel
from pyspark.sql import functions as F, types as T
from reviews import spark_session


def read_games(path, appids):
    games = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            raw_id = row.get("AppID", "")
            if raw_id.isdigit() and int(raw_id) in appids:
                appid = int(raw_id)
                tags = {tag.strip().lower() for field in ("Tags", "Genres")
                        for tag in row.get(field, "").split(",") if tag.strip()}
                games[appid] = {"name": row.get("Name", str(appid)), "tags": tags}
    if len(games) != len(appids):
        raise ValueError(f"Metadata found for {len(games)}/{len(appids)} games")
    return games


def jaccard(left, right):
    union = len(left | right)
    return len(left & right) / union if union else 0.0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="data/parquet/reviews_clean")
    parser.add_argument("--meta", type=Path, default=Path("data/meta/games.csv"))
    parser.add_argument("--appids", type=Path, default=Path("outputs/top50_appids.txt"))
    parser.add_argument("--output", type=Path, default=Path("outputs/similar_games.csv"))
    parser.add_argument("--stats", type=Path, default=Path("outputs/graph_stats.md"))
    args = parser.parse_args()
    ids = [int(x) for x in args.appids.read_text().split()]
    if len(ids) != 50 or len(set(ids)) != 50:
        raise ValueError("Expected exactly 50 top games")
    games = read_games(args.meta, set(ids))
    spark = spark_session("Steam game graph")
    try:
        game_authors = (spark.read.parquet(args.input).where(F.col("appid").isin(ids))
                        .select("appid", F.col("reviewer_id").alias("author_id"))
                        .where(F.col("author_id").isNotNull() & (F.col("author_id") != ""))
                        .distinct().persist(StorageLevel.DISK_ONLY))
        multi_authors = (game_authors.groupBy("author_id").agg(F.count("appid").alias("games_reviewed"))
                         .where(F.col("games_reviewed") >= 2).select("author_id")
                         .persist(StorageLevel.DISK_ONLY))
        author_edges = (game_authors.join(multi_authors, "author_id")
                        .select(F.concat(F.lit("game:"), F.col("appid")).alias("src"),
                                F.concat(F.lit("author:"), F.col("author_id")).alias("dst"),
                                F.lit("game_author").alias("edge_type"))
                        .persist(StorageLevel.DISK_ONLY))
        tag_pairs = sorted((appid, tag) for appid, game in games.items() for tag in game["tags"])
        tag_schema = T.StructType([T.StructField("appid", T.LongType()), T.StructField("tag", T.StringType())])
        tag_df = spark.createDataFrame(tag_pairs, tag_schema)
        tag_edges = tag_df.select(F.concat(F.lit("game:"), F.col("appid")).alias("src"),
                                  F.concat(F.lit("tag:"), F.col("tag")).alias("dst"),
                                  F.lit("game_tag").alias("edge_type"))
        game_vertices = spark.createDataFrame([(f"game:{i}", "game") for i in ids], ["id", "kind"])
        tag_vertices = spark.createDataFrame([(f"tag:{t}", "tag") for t in sorted({t for _, t in tag_pairs})], ["id", "kind"])
        author_vertices = multi_authors.select(F.concat(F.lit("author:"), "author_id").alias("id"),
                                                F.lit("author").alias("kind"))
        vertices = game_vertices.unionByName(tag_vertices).unionByName(author_vertices)
        edges = tag_edges.unionByName(author_edges)
        graph = GraphFrame(vertices, edges)
        vertex_count = graph.vertices.count()
        edge_count = graph.edges.count()
        author_count = multi_authors.count()
        author_edge_count = author_edges.count()
        tag_edge_count = len(tag_pairs)
        reviewer_rows = (author_edges.select(F.regexp_extract("src", r"game:(\d+)", 1).cast("long").alias("appid"),
                                            F.regexp_extract("dst", r"author:(.*)", 1).alias("author_id"))
                         .groupBy("appid").agg(F.collect_set("author_id").alias("authors")).collect())
        reviewer_sets = {int(row.appid): set(row.authors) for row in reviewer_rows}
        for appid in ids:
            reviewer_sets.setdefault(appid, set())
        output = []
        for appid in ids:
            ranked = []
            for other in ids:
                if appid == other:
                    continue
                tags_a, tags_b = games[appid]["tags"], games[other]["tags"]
                authors_a, authors_b = reviewer_sets[appid], reviewer_sets[other]
                shared_tags = len(tags_a & tags_b)
                shared_authors = len(authors_a & authors_b)
                sim = .5 * jaccard(tags_a, tags_b) + .5 * jaccard(authors_a, authors_b)
                ranked.append((sim, other, shared_tags, shared_authors))
            ranked.sort(key=lambda item: (-item[0], item[1]))
            output += [{"appid": appid, "similar_appid": other, "similar_name": games[other]["name"],
                        "shared_tags": shared_tags, "shared_authors": shared_authors, "sim": round(sim, 6)}
                       for sim, other, shared_tags, shared_authors in ranked[:5]]
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(output[0]))
            writer.writeheader()
            writer.writerows(output)
        args.stats.write_text("# Steam game graph\n\n"
                              f"- Vertices: {vertex_count:,} (games 50, tags {len(tag_vertices.collect()):,}, multi-game authors {author_count:,}).\n"
                              f"- Edges: {edge_count:,} (game-tag {tag_edge_count:,}, game-author {author_edge_count:,}).\n"
                              "- Similarity: 0.5 × tag Jaccard + 0.5 × multi-game reviewer Jaccard.\n"
                              "- Community detection: not run (optional).\n", encoding="utf-8")
        print(f"GraphFrame vertices={vertex_count} edges={edge_count} output_rows={len(output)}", flush=True)
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
