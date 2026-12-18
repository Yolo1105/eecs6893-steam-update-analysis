"""Run the saved dashboard model against one or both pinned external sources."""
import argparse
import csv
import hashlib
import io
import json
import re
from pathlib import Path

import joblib
import numpy as np
import sklearn
from sklearn.model_selection import train_test_split

from verify import HERE, ROOT, MODELS, SUBJECTS, check, game_split, rows, verify_models
from weak_label import TOPICS, NEGATIVE

SREC_SHA = "67bc672a2d7f1a11eb12f7f9ecbd02c6d13a93be17090fff419d18673e323bfb"
REVIEWS_SHA = "f9045b952df46ebb224ca8c1b166be0835631afd1f6889e9d18b99ea9f578969"


def read_source(path, digest):
    data = path.read_bytes()
    check(f"{path.name} SHA-256", hashlib.sha256(data).hexdigest(), digest)
    return data.decode("utf-8")


def check_split():
    training, archive = game_split()
    train, held = train_test_split(np.array(sorted(archive)), test_size=0.2, random_state=42)
    baseline = json.loads((ROOT / "outputs/baseline_metrics.json").read_text(encoding="utf-8"))
    check("Dashboard split sizes", (len(train), len(held)), (baseline["train_games"], baseline["test_games"]))
    check("Training titles", set(train), training)
    check("Held-out titles", set(held), archive - training)


def flags(texts, models, topics):
    features = models["vectorizer"].transform(texts)
    results = [{} for _ in texts]
    for topic in topics:
        # Follow score_all.py and daily_topics.py, including the float32 storage step.
        probabilities = models[topic].predict_proba(features)[:, 1].astype("float32")
        if not np.isfinite(probabilities).all():
            raise ValueError(f"Non-finite {topic} probability")
        for row, probability in zip(results, probabilities, strict=True):
            row[topic] = int(probability > 0.5)
    return results


def gate_inputs(text, up):
    tokens = " " + re.sub("[^a-z0-9]+", " ", text.lower()) + " "
    keyword = any(f" {term} " in tokens for terms in TOPICS.values() for term in terms)
    negative = any(f" {term} " in tokens for term in NEGATIVE)
    return dict(recommended=int(up), any_keyword=int(keyword), negative_word=int(negative))


def srec(path, models):
    records = list(csv.DictReader(io.StringIO(read_source(path, SREC_SHA), newline="")))
    predicted = flags([r["review"] for r in records], models, ("price", "bugs", "performance"))
    return [dict(srec_test_row=i, appid=r["appid"], label_price=r["label_price"],
                 label_technical=r["label_technical"], **gate_inputs(r["review"], r["label_recommended"]),
                 **prediction)
            for i, (r, prediction) in enumerate(zip(records, predicted, strict=True), 1)]


def gauge(folder, models):
    pilot = json.loads((HERE / "counts.json").read_text(encoding="utf-8"))
    data = read_source(folder / "gold-text.jsonl", pilot["recovered_file_sha256"])
    selected = []
    known = set()
    for line, r in zip(data.splitlines(), rows("decisions.csv"), strict=True):
        claim = json.loads(line)
        text = claim.pop("text")
        check("Human annotation", {k: str(v) for k, v in claim.items()}, {k: r[k] for k in claim})
        check("Statement length", len(text.encode()), claim["end"] - claim["start"])
        if r["eligible"] == "1":
            selected.append((claim, text))
            if claim["subject"] in SUBJECTS and claim["polarity"] == "complaint":
                known.add(claim["review_id"])

    predicted = flags([t for _, t in selected], models, SUBJECTS.values())
    statements = [dict(app_id=r["app_id"], review_id=r["review_id"], index=r["index"], **p)
                  for (r, _), p in zip(selected, predicted, strict=True)]
    facts = {}
    for line in read_source(folder / "reviews.jsonl", REVIEWS_SHA).splitlines():
        r = json.loads(line)
        if r["review_id"] in known:
            facts[r["review_id"]] = r
    full = []
    for rid in sorted(known):
        fact = facts[rid]
        text = read_source(folder / "full" / f"{rid}.txt", fact["text_sha256"])
        raw = text.encode()
        check("Full review length", len(raw), fact["text_bytes"])
        for claim, part in selected:
            if claim["review_id"] == rid:
                check("Review app ID", fact["app_id"], claim["app_id"])
                if raw[claim["start"]:claim["end"]] != part.encode():
                    raise ValueError(f"Statement does not belong to review {rid}")
        full.append(dict(app_id=fact["app_id"], review_id=rid, text_sha256=fact["text_sha256"],
                         **gate_inputs(text, fact["voted_up"]), **flags([text], models, SUBJECTS.values())[0]))
    return {"statements.csv": statements, "reviews.csv": full}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--srec", type=Path, help="Unmodified v1 test.csv")
    parser.add_argument("--gauge", type=Path, help="Prepared SteamGauge folder (see README)")
    parser.add_argument("--out", type=Path, help="Save decisions without text to a new directory")
    args = parser.parse_args()
    if not (args.srec or args.gauge):
        parser.error("Supply --srec, --gauge or both")
    check("Dashboard scikit-learn", sklearn.__version__, "1.9.1")
    check_split()
    verify_models()
    models = {name: joblib.load(ROOT / "models" / "baseline" / f"{name}.joblib") for name in MODELS}
    outputs = {}
    if args.srec:
        outputs["srec.csv"] = srec(args.srec, models)
    if args.gauge:
        outputs.update(gauge(args.gauge, models))
    if args.out:
        args.out.mkdir(parents=True)
    for name, records in outputs.items():
        stream = io.StringIO(newline="")
        writer = csv.DictWriter(stream, fieldnames=records[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
        if args.out:
            (args.out / name).write_bytes(stream.getvalue().encode())
        if stream.getvalue() != (HERE / name).read_text(encoding="utf-8"):
            raise ValueError(f"Fresh decisions differ from {name}")
        print(f"VERIFIED  {name}: {len(records)} rows recomputed with the dashboard model.")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError) as error:
        raise SystemExit(f"FAILED: {error}") from error
