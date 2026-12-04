"""Train five TF-IDF logistic regressions from a proportional game-stratified sample."""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pyarrow.dataset as ds
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_fscore_support
from sklearn.model_selection import train_test_split

TOPICS = ("performance", "bugs", "balance", "content", "price")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="data/parquet/weak_labels")
    parser.add_argument("--model-dir", type=Path, default=Path("models/baseline"))
    parser.add_argument("--output", type=Path, default=Path("outputs/baseline_metrics.json"))
    parser.add_argument("--sample-size", type=int, default=2_000_000)
    args = parser.parse_args()
    dataset = ds.dataset(args.input, format="parquet", partitioning="hive")
    total = dataset.count_rows()
    fraction = min(1.0, args.sample_size / total)
    rng = np.random.default_rng(42)
    columns = ["appid", "review"] + [f"t_{topic}" for topic in TOPICS]
    pieces = []
    for batch in dataset.to_batches(columns=columns, batch_size=20_000):
        frame = batch.to_pandas()
        chosen = rng.random(len(frame)) < fraction
        if chosen.any():
            pieces.append(frame.loc[chosen])
    sample = pd.concat(pieces, ignore_index=True)
    del pieces
    games = np.sort(sample.appid.unique())
    train_games, test_games = train_test_split(games, test_size=0.2, random_state=42)
    train = sample.appid.isin(train_games).to_numpy()
    test = ~train
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), max_features=200_000,
                                 min_df=5, dtype=np.float32, strip_accents="unicode")
    x_train = vectorizer.fit_transform(sample.loc[train, "review"].fillna(""))
    x_test = vectorizer.transform(sample.loc[test, "review"].fillna(""))
    args.model_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(vectorizer, args.model_dir / "vectorizer.joblib", compress=3)
    metrics = {"dataset_rows": total, "sample_rows": len(sample), "train_rows": int(train.sum()),
               "test_rows": int(test.sum()), "train_games": len(train_games),
               "test_games": len(test_games), "features": len(vectorizer.vocabulary_), "topics": {}}
    for topic in TOPICS:
        label = f"t_{topic}"
        model = LogisticRegression(max_iter=100, solver="liblinear", class_weight="balanced")
        model.fit(x_train, sample.loc[train, label].to_numpy())
        predicted = model.predict(x_test)
        precision, recall, f1, _ = precision_recall_fscore_support(
            sample.loc[test, label], predicted, average="binary", zero_division=0)
        metrics["topics"][topic] = {"precision": float(precision), "recall": float(recall), "f1": float(f1)}
        joblib.dump(model, args.model_dir / f"{topic}.joblib", compress=3)
        print(f"{topic}: F1={f1:.4f}", flush=True)
    metrics["macro_f1"] = float(np.mean([metrics["topics"][t]["f1"] for t in TOPICS]))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    lines = ["# TF-IDF logistic regression baseline", "",
             f"- Sample: {len(sample):,} / {total:,} reviews; game-disjoint split: {len(train_games)} train / {len(test_games)} test games.",
             f"- TF-IDF: 1–2 gram, max_features=200,000; fitted features={metrics['features']:,}.",
             "- Labels are weak supervision rules, so these scores measure agreement with the rules, not human-verified accuracy.",
             "", "| Topic | Precision | Recall | F1 |", "| --- | ---: | ---: | ---: |"]
    for topic in TOPICS:
        row = metrics["topics"][topic]
        lines.append(f"| {topic} | {row['precision']:.3f} | {row['recall']:.3f} | {row['f1']:.3f} |")
    lines += ["", f"Macro-F1: **{metrics['macro_f1']:.3f}**."]
    args.output.with_suffix(".md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
