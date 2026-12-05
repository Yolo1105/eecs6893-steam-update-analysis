"""Compare two multi-label models on identical game-disjoint reviews."""
import argparse
import csv
import hashlib
import json
import re
import time
import unicodedata
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.dataset as ds
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_fscore_support
from sklearn.model_selection import train_test_split

from train_baseline import TOPICS

BASE = "distilbert/distilbert-base-uncased"
REVISION = "12040accade4e8a0f71eabdb258fecc2e7e948be"
WEIGHTS_SHA256 = "5e3f1108e3cb34ee048634875d8482665b65ac713291a7e32396fb18f6ff0063"
KEY = ["appid", "review_id"]
TARGETS = ["t_" + name for name in TOPICS]
MODELS = ("tfidf", "distilbert")
SEED, PANEL_SIZE = 42, 300
LOCAL = Path("data/comparison")
REPORT = Path("outputs/model_comparison.json")


def text_key(text):
    return re.sub(r"[\W_]+", " ", unicodedata.normalize("NFKC", text).casefold()).strip()


def safe_cell(text):
    # CSV quoting alone cannot stop spreadsheets interpreting formulas.
    first = unicodedata.normalize("NFKC", text).lstrip().lstrip("\ufeff").lstrip()
    if first.startswith(("=", "+", "-", "@")) or text.startswith(("\t", "\r", "\n")):
        return "'" + text
    return text


def split_rows(frame, games, train_size, test_size):
    if frame.duplicated(KEY).any() or not frame.appid.isin(games).all():
        raise ValueError("Duplicate review key or unknown game")
    if not frame.review_id.str.fullmatch(r"[0-9]+", na=False).all() or frame.review.isna().any():
        raise ValueError("Missing text or invalid Steam review ID")
    train_games, test_games = train_test_split(sorted(games), test_size=0.2, random_state=SEED)
    # Order by identity, never Spark file order, vote, topic or model prediction.
    rank = [hashlib.sha256(f"{a}:{r}".encode()).digest() for a, r in zip(frame.appid, frame.review_id)]
    ordered = frame.iloc[sorted(range(len(rank)), key=rank.__getitem__)]
    unique = ordered.loc[~ordered.review.map(text_key).duplicated()]
    held = unique[unique.appid.isin(test_games)]
    # Do not truncate panel text to fit a spreadsheet cell.
    fits = held.review.map(lambda s: len(s.encode("utf-16-le")) <= 2 * 32766)
    panel = held[fits].head(PANEL_SIZE)[KEY + ["review"]]
    test = held.drop(panel.index).head(test_size)
    train = unique[unique.appid.isin(train_games)].head(train_size)
    if (len(train), len(test), len(panel)) != (train_size, test_size, PANEL_SIZE):
        raise ValueError("Insufficient distinct reviews for the requested split")
    split = {"input_rows": len(frame), "unique_texts": len(unique),
             "train_games": sorted(train_games), "held_out_games": sorted(test_games)}
    for name, part in [("train", train), ("test", test), ("human", panel)]:
        keys = part[KEY].to_csv(index=False, lineterminator="\n").encode()
        split[name] = {"rows": len(part), "games_represented": part.appid.nunique(),
                       "ordered_keys_sha256": hashlib.sha256(keys).hexdigest()}
    return train, test, panel, split


def metrics(truth, predictions):
    p, r, f1, n = precision_recall_fscore_support(truth, predictions, average=None, zero_division=0)
    result = {topic: {"precision": p[i], "recall": r[i], "f1": f1[i], "support": int(n[i])}
              for i, topic in enumerate(TOPICS)}
    result["macro"] = {"precision": p.mean(), "recall": r.mean(), "f1": f1.mean()}
    return result


def fit_tfidf(texts, labels, held_texts):
    encoder = TfidfVectorizer(ngram_range=(1, 2), max_features=200_000,
                              min_df=5, dtype=np.float32, strip_accents="unicode")
    x, held = encoder.fit_transform(texts), encoder.transform(held_texts)
    predictions = []
    for y in labels.T:
        model = LogisticRegression(max_iter=100, solver="liblinear",
                                   class_weight="balanced", random_state=SEED)
        predictions.append(model.fit(x, y).predict_proba(held)[:, 1] > 0.5)
    return np.column_stack(predictions), {"features": x.shape[1]}


def fit_distilbert(texts, labels, held_texts, args):
    import torch
    from transformers import DistilBertForSequenceClassification, DistilBertTokenizerFast

    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    torch.manual_seed(SEED)
    if args.base:
        with (args.base / "model.safetensors").open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != WEIGHTS_SHA256:
                raise ValueError("Base weights do not match the pinned DistilBERT revision")
    source = str(args.base) if args.base else BASE
    options = {"local_files_only": True} if args.base else {"revision": REVISION}
    tokenizer = DistilBertTokenizerFast.from_pretrained(source, **options)
    model = DistilBertForSequenceClassification.from_pretrained(
        source, **options, use_safetensors=True, problem_type="multi_label_classification",
        id2label=dict(enumerate(TOPICS)), label2id={t: i for i, t in enumerate(TOPICS)},
        num_labels=len(TOPICS)).to(device)
    encoded = tokenizer(texts + held_texts, truncation=True, padding="max_length",
                        max_length=128, return_tensors="pt")

    def logits(indices):
        return model(**{k: v[indices].to(device) for k, v in encoded.items()}).logits

    y = torch.tensor(labels, dtype=torch.float32)
    weights = (len(y) - y.sum(0)) / y.sum(0)
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=weights.to(device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5)
    print(f"Fine-tuning on {device}, {len(y):,} rows, {args.epochs} epochs", flush=True)
    model.train()
    for epoch in range(args.epochs):
        batches = torch.randperm(len(y)).split(args.batch_size)
        for step, ids in enumerate(batches, 1):
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(logits(ids), y[ids].to(device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            if step == 1 or step % 100 == 0 or step == len(batches):
                print(f"Epoch {epoch+1}, step {step}/{len(batches)}, loss {loss.item():.4f}", flush=True)
    model.eval()
    with torch.no_grad():
        batches = torch.arange(len(y), len(y) + len(held_texts)).split(args.batch_size)
        scores = torch.cat([logits(ids).cpu() for ids in batches])
    if not torch.isfinite(scores).all():
        raise ValueError("Non-finite logits after training")
    if args.save_model:
        model.save_pretrained(args.directory / "distilbert", safe_serialization=True)
        tokenizer.save_pretrained(args.directory / "distilbert")
    return (scores.sigmoid().numpy() > 0.5), {
        "base": BASE, "revision": REVISION, "device": device, "max_length": 128,
        "epochs": args.epochs, "batch_size": args.batch_size, "learning_rate": 2e-5,
        "positive_weights": dict(zip(TOPICS, weights.tolist()))}


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def run(args):
    games = [int(line) for line in args.games.read_text().splitlines()]
    if len(games) != 315 or len(set(games)) != 315:
        raise ValueError("Expected all 315 eligible games from the archive")
    source = ds.dataset(args.input, format="parquet", partitioning="hive")
    if source.count_rows() != 60_438:
        raise ValueError("Expected 60,438 unique review keys after cleaning the reduced archive")
    frame = source.to_table(columns=KEY + ["review"] + TARGETS).to_pandas()
    train, test, panel, split = split_rows(frame, games, args.train_size, args.test_size)
    blind = panel.assign(review=panel.review.map(safe_cell), **dict.fromkeys(TOPICS, ""))
    args.directory.mkdir(parents=True, exist_ok=True)
    path = args.directory / "blind.csv"
    content = blind.to_csv(index=False, lineterminator="\r\n").encode("utf-8-sig")
    if not path.exists():
        path.write_bytes(content)
    elif path.read_bytes() != content:
        raise ValueError(f"Refusing to overwrite {path}. Choose a new --directory.")
    print(f"Blind panel: {path}", flush=True)
    if args.command == "panel":
        return

    for part in [train, test]:
        if not part[TARGETS].isin([0, 1]).all().all():
            raise ValueError("Weak labels must be binary")
    if not train[TARGETS].nunique().eq(2).all():
        raise ValueError("Training requires positive and negative examples of each topic")
    held = pd.concat([test, panel], ignore_index=True)
    inputs = train.review.tolist(), train[TARGETS].to_numpy(), held.review.tolist()
    report = {"reference": "keyword weak labels", "human_evaluation": "pending",
              "seed": SEED, "threshold": ">0.5", "split": split,
              "versions": {k: version(k) for k in ("scikit-learn", "torch", "transformers")}}
    predictions = held[KEY].copy()
    for name in MODELS:
        start = time.perf_counter()
        pred, cfg = fit_tfidf(*inputs) if name == "tfidf" else fit_distilbert(*inputs, args)
        report[name] = {"config": cfg, "fit_and_predict_seconds": round(time.perf_counter() - start, 2),
                        "metrics": metrics(test[TARGETS].to_numpy(), pred[:len(test)])}
        predictions[[f"{name}_{t}" for t in TOPICS]] = pred.astype(int)
        print(name, report[name]["metrics"]["macro"], flush=True)
    frozen = args.directory / "human_predictions.csv"
    predictions.iloc[len(test):].to_csv(frozen, index=False, lineterminator="\n")
    report["human_predictions_sha256"] = hashlib.sha256(frozen.read_bytes()).hexdigest()
    predictions.iloc[:len(test)].join(test[TARGETS].reset_index(drop=True)).to_csv(
        args.directory / "test_predictions.csv", index=False)
    write_json(args.output, report)


def read_panel(path, fields, allow_text=False):
    with path.open(encoding="utf-8-sig", newline="") as file:
        rows = csv.reader(file, strict=True)
        header = next(rows, [])
        expected = KEY + fields + (["review"] if allow_text and "review" in header else [])
        if sorted(header) != sorted(expected):
            raise ValueError(f"Expected columns: {', '.join(expected)}")
        data = list(rows)
    if len(data) != PANEL_SIZE or any(len(row) != len(header) for row in data):
        raise ValueError(f"Expected {PANEL_SIZE} complete rows")
    frame = pd.DataFrame(data, columns=header)
    if frame.duplicated(KEY).any() or not all(frame[k].str.fullmatch(r"[0-9]+").all() for k in KEY):
        raise ValueError("Duplicate or invalid review keys")
    if not frame[fields].isin(["0", "1"]).all().all():
        raise ValueError("All five topics require a literal 0 or 1 on every row")
    return frame.set_index(KEY)[fields].astype(int).sort_index()


def score(labels, predictions, report):
    digest = hashlib.sha256(predictions.read_bytes()).hexdigest()
    if digest != json.loads(report.read_text(encoding="utf-8"))["human_predictions_sha256"]:
        raise ValueError("Predictions do not match the frozen run")
    truth = read_panel(labels, list(TOPICS), allow_text=True)
    fields = {m: [f"{m}_{t}" for t in TOPICS] for m in MODELS}
    pred = read_panel(predictions, fields["tfidf"] + fields["distilbert"])
    if not truth.index.equals(pred.index):
        raise ValueError("Label keys do not match the reserved human panel")
    return {"reference": "supplied human labels", "rows": len(truth),
            "labels_sha256": hashlib.sha256(labels.read_bytes()).hexdigest(),
            "human_predictions_sha256": digest,
            **{name: metrics(truth, pred[cols]) for name, cols in fields.items()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("train")
    panel = commands.add_parser("panel", help="recreate the blind sheet without fitting models")
    for cmd in (train, panel):
        cmd.add_argument("--input", default="data/parquet/weak_labels")
        cmd.add_argument("--games", type=Path, default=Path("data/game_ids.txt"))
        cmd.add_argument("--directory", type=Path, default=LOCAL)
        cmd.add_argument("--train-size", type=int, default=12000)
        cmd.add_argument("--test-size", type=int, default=3000)
    train.add_argument("--base", type=Path, help="local checkout of the pinned checkpoint")
    train.add_argument("--epochs", type=int, default=2)
    train.add_argument("--batch-size", type=int, default=16)
    train.add_argument("--save-model", action="store_true")
    train.add_argument("--output", type=Path, default=REPORT)
    human = commands.add_parser("score", help="score completed labels without loading either model")
    human.add_argument("--labels", type=Path, required=True)
    human.add_argument("--predictions", type=Path, default=LOCAL / "human_predictions.csv")
    human.add_argument("--report", type=Path, default=REPORT)
    human.add_argument("--output", type=Path, default=Path("outputs/human_comparison.json"))
    args = parser.parse_args()
    if args.command == "score":
        result = score(args.labels, args.predictions, args.report)
        write_json(args.output, result)
        print(f"{result['rows']} labeled reviews scored in {args.output}")
        return
    if min(args.train_size, args.test_size, getattr(args, "epochs", 1), getattr(args, "batch_size", 1)) < 1:
        parser.error("Sizes and epochs must be positive")
    run(args)


if __name__ == "__main__":
    main()
