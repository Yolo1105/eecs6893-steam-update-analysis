"""Check the archived Price models on SRec's independently annotated English test set."""
import argparse
import hashlib
import io
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.dataset as ds
import torch
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
from transformers import DistilBertForSequenceClassification, DistilBertTokenizerFast

from model_comparison import KEY, LOCAL, REPORT, TOPICS, fit_tfidf, split_rows, text_key, write_json
from weak_label import TOPICS as KEYWORDS

SREC_REVISION = "6758afdfdda81ed46611810ba11d07cc1ca3a2e4"
SREC_URL = f"https://raw.githubusercontent.com/ilos-vigil/steam-review-aspect-dataset/{SREC_REVISION}/dataset/v1/test.csv"
SREC_SHA256 = "67bc672a2d7f1a11eb12f7f9ecbd02c6d13a93be17090fff419d18673e323bfb"
WEIGHTS_SHA256 = "a66e3d44fedc5083ac33aaa184784fdeead84d5cb532c492e4d278e105c315c6"


def external_rows(path, train):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != SREC_SHA256:
        raise ValueError("Expected the original pinned SRec v1 test CSV")
    frame = pd.read_csv(io.BytesIO(data), usecols=["appid", "review", "label_price"])
    if (len(frame) != 200 or frame.isna().any().any() or
            not frame.label_price.isin([0, 1]).all() or frame.label_price.sum() != 47):
        raise ValueError("Expected 200 labeled SRec rows with 47 Price mentions")

    keys = frame.review.map(text_key)
    duplicate = keys.duplicated()
    training_copy = ~duplicate & keys.isin(train.review.map(text_key))
    retained = frame.loc[~(duplicate | training_copy)]
    shared = retained.appid.isin(train.appid)
    selection = {
        "published_rows": len(frame), "published_price_positives": int(frame.label_price.sum()),
        "duplicate_normalized_texts_removed": int(duplicate.sum()),
        "normalized_training_text_matches_removed": int(training_copy.sum()),
        "review_id_check": "Unavailable: SRec provides appid but no review or reviewer identifier.",
        "evaluated_rows": len(retained), "evaluated_price_positives": int(retained.label_price.sum()),
        "evaluated_games": int(retained.appid.nunique()),
        "training_games_also_evaluated": sorted(int(g) for g in retained.loc[shared, "appid"].unique()),
        "evaluated_rows_from_training_games": int(shared.sum()),
    }
    return retained, selection


def price_rule(text):
    # Same ASCII token boundaries and space-padded whole terms as weak_label.py.
    tokens = " " + re.sub(r"[^a-z0-9]+", " ", text.lower()) + " "
    return any(" " + term + " " in tokens for term in KEYWORDS["price"])


def frozen_price(texts, checkpoint, config):
    with (checkpoint / "model.safetensors").open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != WEIGHTS_SHA256:
            raise ValueError("Expected the saved weights from the archived matched model")
    tokenizer = DistilBertTokenizerFast.from_pretrained(checkpoint, local_files_only=True)
    model = DistilBertForSequenceClassification.from_pretrained(
        checkpoint, local_files_only=True, use_safetensors=True)
    if model.config.id2label != dict(enumerate(TOPICS)) or config["max_length"] != 128:
        raise ValueError("Archived label order or token limit changed")
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    model.to(device).eval()
    scores = []
    batch_size = config["batch_size"]
    with torch.inference_mode():
        for i in range(0, len(texts), batch_size):
            batch = tokenizer(texts[i:i + batch_size], truncation=True, padding="max_length",
                              max_length=config["max_length"], return_tensors="pt").to(device)
            scores.append(model(**batch).logits[:, TOPICS.index("price")].cpu())
    scores = torch.cat(scores)
    if not torch.isfinite(scores).all():
        raise ValueError("Non-finite saved-model Price score")
    return (scores.sigmoid().numpy() > 0.5), device


def evaluate(test_csv, checkpoint, decisions_path=None):
    report = json.loads(REPORT.read_text(encoding="utf-8"))
    games = [int(g) for g in Path("data/game_ids.txt").read_text().splitlines()]
    source = ds.dataset("data/model/weak", format="parquet", partitioning="hive")
    frame = source.to_table(columns=KEY + ["review", "t_price"]).to_pandas()
    train, test, _, split = split_rows(frame, games, 12_000, 3_000)
    if split != report["split"] or report["threshold"] != ">0.5":
        raise ValueError("Reconstructed ordered keys or threshold differ from the archived run")
    archived = pd.read_csv("outputs/test_predictions.csv.gz", dtype={"review_id": str})
    if not np.array_equal(test[KEY].to_numpy(), archived[KEY].to_numpy()):
        raise ValueError("Archived predictions do not align with ordered test keys")
    external, selection = external_rows(test_csv, train)
    texts = test.review.tolist() + external.review.tolist()
    # The five original logistic regressions fit independently on the same vocabulary.
    tfidf, config = fit_tfidf(train.review.tolist(), train[["t_price"]].to_numpy(), texts)
    if config != report["tfidf"]["config"]:
        raise ValueError("Reconstructed TF-IDF feature count differs from the archived run")
    distilbert, device = frozen_price(texts, checkpoint, report["distilbert"]["config"])
    tests = {"keyword_rule": ("t_price", np.array([price_rule(t) for t in texts])),
             "tfidf": ("tfidf_price", tfidf[:, 0]), "distilbert": ("distilbert_price", distilbert)}
    truth = external.label_price.to_numpy()
    row_decisions = pd.DataFrame({"srec_test_row": external.index + 1})
    scores, matches = {}, {}
    for name, (column, predictions) in tests.items():
        matches[name] = int((predictions[:len(test)] == archived[column]).sum())
        if matches[name] != len(test):
            raise ValueError(f"{name}: only {matches[name]}/{len(test)} archived Price decisions match")
        pred = predictions[len(test):]
        row_decisions[name] = pred.astype(int)
        tn, fp, fn, tp = confusion_matrix(truth, pred, labels=[0, 1]).ravel()
        p, r, f1, _ = precision_recall_fscore_support(truth, pred, average="binary", zero_division=0)
        scores[name] = {"tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
                        "precision": float(p), "recall": float(r), "f1": float(f1)}
    if decisions_path is not None:
        csv_text = row_decisions.to_csv(index=False, lineterminator="\n")
        if decisions_path.exists():
            if decisions_path.read_text(encoding="ascii") != csv_text:
                raise ValueError("Saved SRec row decisions differ from the full model run")
        else:
            decisions_path.parent.mkdir(parents=True, exist_ok=True)
            decisions_path.write_bytes(csv_text.encode("ascii"))
    return {
        "scope": "Price mentions only, independently annotated by Sandy Khosasi. No SRec rows used for training, threshold selection or model selection.",
        "source": {"release": "Steam review aspect dataset, May 29, 2024", "license": "CC BY 4.0",
                   "url": SREC_URL, "sha256": SREC_SHA256, "text_field": "review", "label_field": "label_price"},
        "selection": selection,
        "archive_verification": {"train": split["train"], "test": split["test"],
                                 "price_decisions_matching_archive": matches, "threshold": ">0.5",
                                 "distilbert_max_tokens": 128, "distilbert_weights_sha256": WEIGHTS_SHA256,
                                 "inference_device": device, "tfidf_features": config["features"]},
        "scores": scores,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("test_csv", type=Path, help="Unmodified SRec v1 test CSV from the pinned release")
    parser.add_argument("--checkpoint", type=Path, default=LOCAL / "distilbert")
    parser.add_argument("--output", type=Path, default=Path("outputs/external_price.json"))
    parser.add_argument("--decisions", type=Path, default=Path("outputs/external_price_decisions.csv"),
                        help="Verify the saved row decisions, or write them if this file is missing")
    args = parser.parse_args()
    result = evaluate(args.test_csv, args.checkpoint, args.decisions)
    write_json(args.output, result)
    print(json.dumps(result["scores"], indent=2))
