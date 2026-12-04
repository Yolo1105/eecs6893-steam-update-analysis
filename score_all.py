"""Score the complete cleaned-review population carried in weak_labels."""
import argparse
from pathlib import Path
import shutil

import joblib
import pyarrow as pa
import pyarrow.dataset as ds
import pyarrow.parquet as pq

TOPICS = ("performance", "bugs", "balance", "content", "price")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="data/parquet/weak_labels")
    parser.add_argument("--output", type=Path, default=Path("data/parquet/topic_scores"))
    parser.add_argument("--model-dir", type=Path, default=Path("models/baseline"))
    args = parser.parse_args()
    source = ds.dataset(args.input, format="parquet", partitioning="hive")
    vectorizer = joblib.load(args.model_dir / "vectorizer.joblib")
    models = {topic: joblib.load(args.model_dir / f"{topic}.joblib") for topic in TOPICS}
    appids = sorted(int(path.name.split("=")[1]) for path in Path(args.input).glob("appid=*") if path.is_dir())
    if args.output.resolve() == Path(args.input).resolve():
        raise ValueError("Input and output must differ")
    if args.output.exists():
        shutil.rmtree(args.output)
    args.output.mkdir(parents=True)
    schema = pa.schema([("review_id", pa.string()), ("date", pa.date32()),
                        ("recommended", pa.bool_()), ("complaint", pa.bool_())]
                       + [(f"p_{topic}", pa.float32()) for topic in TOPICS])
    columns = ["review_id", "date", "recommended", "complaint", "review"]
    total = 0
    for appid in appids:
        directory = args.output / f"appid={appid}"
        directory.mkdir()
        writer = pq.ParquetWriter(directory / "part-0000.parquet", schema, compression="snappy")
        try:
            scanner = source.scanner(columns=columns, filter=ds.field("appid") == appid, batch_size=10_000)
            for batch in scanner.to_batches():
                frame = batch.to_pandas()
                if frame.empty:
                    continue
                features = vectorizer.transform(frame["review"].fillna(""))
                output = {"review_id": frame["review_id"].astype(str).tolist(),
                          "date": frame["date"].tolist(),
                          "recommended": frame["recommended"].tolist(),
                          "complaint": frame["complaint"].astype(bool).tolist()}
                for topic in TOPICS:
                    output[f"p_{topic}"] = models[topic].predict_proba(features)[:, 1].astype("float32")
                writer.write_table(pa.Table.from_pydict(output, schema=schema))
                total += len(frame)
        finally:
            writer.close()
        if total:
            print(f"{appid}: cumulative {total:,}", flush=True)
    print(f"Scored rows = {total:,}", flush=True)


if __name__ == "__main__":
    main()
