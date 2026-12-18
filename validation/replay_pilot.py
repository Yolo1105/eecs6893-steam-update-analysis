"""Offline check from the project root. Run python -B validation/replay_pilot.py --source PATH --out NEW_DIR.
Source requires the publisher's gold.jsonl and gold-text.jsonl from fetch_text.py --claims gold.jsonl.
Only human primary subjects count. Unmatched flags may concern other aspects of a statement.
"""
import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.dataset as ds
import torch
from transformers import DistilBertForSequenceClassification, DistilBertTokenizerFast

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluate_external_price import WEIGHTS_SHA256
from model_comparison import KEY, LOCAL, REPORT, TOPICS, fit_tfidf, split_rows, text_key, write_json
from weak_label import TOPICS as KEYWORDS

GOLD_SHA = "d3d93d3fe47682e6fb25848a099feb9e25d624a2bff71320e6650c06317b6d60"
ARCHIVE = Path("outputs/test_predictions.csv.gz")
SUBJECTS = {"performance": "performance", "bugs": "bugs", "balance": "difficulty", "content": "content"}
CLAIM = ["app_id", "review_id", "index"]


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def project():
    if (digest(REPORT) != "b8277788646c49435329df520958049a7a8b29ec9453dd70648df5375cb2dc19" or
            digest(ARCHIVE) != "9ca33410b7d26aec222e4ebf8e2dee841c3669ee867f42db2b6ed3cabc4c86d7"):
        raise ValueError("Use the frozen project report and test predictions")
    report = json.loads(REPORT.read_text())
    games = [int(g) for g in Path("data/game_ids.txt").read_text().splitlines()]
    source = ds.dataset("data/model/weak", format="parquet", partitioning="hive")
    frame = source.to_table(columns=KEY + ["review"] + ["t_" + t for t in SUBJECTS]).to_pandas()
    train, test, panel, split = split_rows(frame, games, 12000, 3000)
    archive = pd.read_csv(ARCHIVE, dtype={"review_id": str})
    if (split != report["split"] or report["threshold"] != ">0.5" or
            not np.array_equal(test[KEY].to_numpy(), archive[KEY].to_numpy())):
        raise ValueError("Split, threshold or ordered archive keys changed")
    return report, train, test, panel, archive


def frozen(texts, config):
    checkpoint = LOCAL / "distilbert"
    if digest(checkpoint / "model.safetensors") != WEIGHTS_SHA256:
        raise ValueError("DistilBERT checkpoint changed")
    tokenizer = DistilBertTokenizerFast.from_pretrained(checkpoint, local_files_only=True)
    model = DistilBertForSequenceClassification.from_pretrained(
        checkpoint, local_files_only=True, use_safetensors=True)
    if model.config.id2label != dict(enumerate(TOPICS)) or config["max_length"] != 128:
        raise ValueError("DistilBERT labels or token limit changed")
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model.to(device).eval()
    scores = []
    size = config["batch_size"]
    with torch.inference_mode():
        for i in range(0, len(texts), size):
            batch = tokenizer(texts[i:i + size], truncation=True, padding="max_length",
                              max_length=128, return_tensors="pt").to(device)
            scores.append(model(**batch).logits.cpu())
    logits = torch.cat(scores)
    if not torch.isfinite(logits).all():
        raise ValueError("Non-finite scores")
    return logits.sigmoid().numpy()[:, [TOPICS.index(t) for t in SUBJECTS]] > 0.5, device


def predict(report, train, test, archive, external):
    texts = test.review.tolist() + external
    tokens = [" " + re.sub("[^a-z0-9]+", " ", text.lower()) + " " for text in texts]
    rule = np.array([[any(f" {k} " in text for k in KEYWORDS[t]) for t in SUBJECTS] for text in tokens])
    targets = train[["t_" + t for t in SUBJECTS]].to_numpy()
    tfidf, config = fit_tfidf(train.review.tolist(), targets, texts)
    if config != report["tfidf"]["config"]:
        raise ValueError("TF-IDF vocabulary size changed")
    bert, device = frozen(texts, report["distilbert"]["config"])
    n = len(test)
    matches, decisions = {}, {}
    for name, values in {"keyword": rule, "tfidf": tfidf, "distilbert": bert}.items():
        prefix = "t" if name == "keyword" else name
        matches[name] = {}
        for topic, flags in zip(SUBJECTS, values.T, strict=True):
            matched = int((flags[:n] == archive[f"{prefix}_{topic}"]).sum())
            if matched != n:
                raise ValueError(f"{name} {topic} matched only {matched} of {n} archived decisions")
            matches[name][topic] = matched
            decisions[f"{name}_{topic}"] = flags[n:].astype(int)
    print("Archived decisions reproduced", matches, flush=True)
    return decisions, {"matches": matches, "weights_sha256": WEIGHTS_SHA256, "device": device,
                       "threshold": ">0.5", "tfidf_features": config["features"], "max_length": 128,
                       "split": {k: report["split"][k] for k in ("train", "test", "human")},
                       "versions": {k: version(k) for k in report["versions"]}}


def select(source, train, panel, train_games):
    gold = source / "gold.jsonl"
    recovered = source / "gold-text.jsonl"
    if digest(gold) != GOLD_SHA:
        raise ValueError("Expected the publisher's pinned human gold.jsonl")
    if digest(recovered) != "2fdd3aa49359738b54d93e8b2c80b5528407eb19e0f8493ee9655fef5bff89c6":
        raise ValueError("The 200 recovered statement texts must match the frozen pilot")

    def key(row):
        return tuple(row[k] for k in CLAIM)

    rows = [json.loads(line) for line in gold.read_text(encoding="utf-8").splitlines()]
    indexed = {key(row): row for row in rows}
    if len(rows) != len(indexed) or len(rows) != 200 or any(r["produced_by"] != "a person" for r in rows):
        raise ValueError("Expected 200 distinct human claims")
    # The publisher verifies each full review SHA before extracting these UTF-8 spans.
    texts = {}
    for line in recovered.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        k, text = key(row), row.pop("text")
        if k in texts or row != indexed.get(k) or len(text.encode()) != row["end"] - row["start"]:
            raise ValueError(f"Duplicate, unknown or changed gold claim at {k}")
        texts[k] = text

    training = set(train.review.map(text_key))
    panel_keys = set(zip(panel.appid, panel.review_id))
    panel_texts = set(panel.review.map(text_key))
    reasons = Counter(dict.fromkeys(("unavailable", "non_english", "training_game", "split_wrong",
                                     "ambiguous", "training_copy", "reserved_panel"), 0))
    audit, eligible = [], []
    for row in rows:
        k = key(row)
        text = texts.get(k)
        if text is None:
            reason = "unavailable"
        elif row["language"] != "english":
            reason = "non_english"
        elif row["app_id"] in train_games:
            reason = "training_game"
        elif row["split_wrong"]:
            reason = "split_wrong"
        elif row["ambiguous"]:
            reason = "ambiguous"
        elif text_key(text) in training:
            reason = "training_copy"
        elif k[:2] in panel_keys or text_key(text) in panel_texts:
            reason = "reserved_panel"
        else:
            reason = ""
            eligible.append(text)
        if reason:
            reasons[reason] += 1
        audit.append({**row, "eligible": int(not reason), "exclusion": reason})
    if not eligible:
        raise ValueError("No eligible statements")
    table = pd.DataFrame(audit)
    kept = table[table.eligible == 1]
    selection = {"published": len(rows), "recovered": len(texts), "excluded_first_reason": reasons,
                 "eligible": len(eligible), "reviews": kept.review_id.nunique(), "games": kept.app_id.nunique(),
                 "distinct_texts": len(set(eligible)), "distinct_normalized_texts": len(set(map(text_key, eligible))),
                 "normalized_repeats_retained": len(eligible) - len(set(map(text_key, eligible))),
                 "primary_subjects": Counter(kept.subject), "other_subjects": int((~kept.subject.isin(SUBJECTS.values())).sum())}
    return table, eligible, selection


def summarize(kept):
    counts = {}
    for topic, subject in SUBJECTS.items():
        reference = kept.subject == subject
        positives = kept[reference]
        item = {"human_subject": subject, "positives": len(positives),
                "reviews": positives.review_id.nunique(), "games": positives.app_id.nunique()}
        for method in ("keyword", "tfidf", "distilbert"):
            flagged = kept[f"{method}_{topic}"] == 1
            item[method] = {"flagged": int(flagged.sum()), "matched_primary": int((flagged & reference).sum()),
                            "missed_primary": int((~flagged & reference).sum()),
                            "unmatched_flags": int((flagged & ~reference).sum())}
        counts[topic] = item
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a new output directory.")
    report, train, test, panel, archive = project()
    table, texts, selection = select(args.source, train, panel, set(report["split"]["train_games"]))
    decisions, verification = predict(report, train, test, archive, texts)
    kept = table.eligible == 1
    for name, values in decisions.items():
        table.loc[kept, name] = values
        table[name] = table[name].astype("Int64")
    result = {
        "source": "https://huggingface.co/datasets/Aureliolo/game-review-claims/tree/54a127f6a0f0b108838927ec39e4c58bcc6d7c1e",
        "gold_sha256": GOLD_SHA, "recovered_file_sha256": digest(args.source / "gold-text.jsonl"),
        "scope": "One person's primary subjects, all polarities. Claims are the units. The team panel is separate.",
        "limits": "Difficulty covers more than project balance. SteamGauge puts crashes under bugs. "
                  "Unmatched flags cannot establish false positives on a multi-label task.",
        "selection": selection, "archive_verification": verification, "topics": summarize(table[kept])}
    args.out.mkdir(parents=True)
    table.to_csv(args.out / "decisions.csv", index=False, lineterminator="\n")
    write_json(args.out / "counts.json", result)
    if (args.out / "decisions.csv").read_bytes() != Path(__file__).with_name("decisions.csv").read_bytes().replace(b"\r\n", b"\n"):
        raise ValueError("Rebuilt pilot decisions differ from the archived pilot")
    print("VERIFIED  All 200 pilot records match, including exclusions and 179 sets of predictions.")


if __name__ == "__main__":
    main()
