"""Rebuild anonymous daily counts from the fixed Kaggle ZIP and the saved dashboard models."""
import argparse
import csv
import io
import sys
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import pandas as pd
import sklearn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from check import MODELS, ROOT, TOPICS, flags, gate_inputs, verify_models

COLUMNS = ["appid", "date", "review_count", "recommended_count", "complaint_count", *TOPICS]


def extract(source, output, games):
    """Partition complete quoted records by game, keeping the original eligibility rule."""
    csv.field_size_limit(10_000_000)
    sizes = Counter()
    with ExitStack() as stack, zipfile.ZipFile(source) as archive, archive.open("steam_reviews.csv") as member:
        info = archive.getinfo("steam_reviews.csv")
        if (info.file_size, info.CRC) != (8_171_787_229, 0x18CA39FB):
            raise ValueError("Expected the January 2021 steam_reviews.csv")
        writers = {}
        for app in games:
            stream = stack.enter_context((output / f"{app}.csv").open("w", newline="", encoding="utf-8"))
            writers[app] = csv.writer(stream)
        rows = csv.reader(io.TextIOWrapper(member, encoding="utf-8-sig", newline=""), strict=True)
        if next(rows)[1:9] != ["app_id", "app_name", "review_id", "language", "review",
                              "timestamp_created", "timestamp_updated", "recommended"]:
            raise ValueError("Unexpected source schema")
        for n, row in enumerate(rows, 1):
            app = row[1]
            sizes[app] += 1
            if app in writers and row[4].lower().strip() in {"english", "en", "en-us", "en-gb"}:
                if len(row[5].split(None, 2)) >= 3:
                    writers[app].writerow([row[3], row[6], row[7], row[8], row[5]])
    if n != 21_747_371 or len(sizes) != 315 or {app for app, _ in sizes.most_common(50)} != set(games):
        raise ValueError("Different archive or top 50")
    print(f"Checked {n:,} raw rows, {len(sizes)} games and top 50 membership.", flush=True)


def load_models():
    global models
    if sklearn.__version__ != "1.9.1":
        raise ValueError("Use scikit-learn 1.9.1 with these saved weights")
    verify_models()
    models = {name: joblib.load(ROOT / "models" / "baseline" / f"{name}.joblib") for name in MODELS}


def aggregate(path):
    """Resolve eligible revisions before counting. Only complaints can contribute a topic."""
    latest = {}
    csv.field_size_limit(10_000_000)
    with path.open(newline="", encoding="utf-8") as stream:
        for n, (rid, created, updated, vote, text) in enumerate(csv.reader(stream, strict=True), 1):
            if not rid.strip() or vote not in {"False", "True"}:
                raise ValueError(f"Unexpected review identity or vote for game {path.stem}")
            item = int(updated), int(created), vote == "True", text
            previous = latest.get(rid)
            if previous is None or item[0] > previous[0]:
                latest[rid] = item
            elif item[0] == previous[0] and item != previous:
                raise ValueError("Conflicting revisions at the same time. Use clean.py to break ties.")
    daily = defaultdict(Counter)
    complaints = []
    for _, created, up, text in latest.values():
        day = datetime.fromtimestamp(created, timezone.utc).date().isoformat()
        counts = daily[day]
        counts["review_count"] += 1
        counts["recommended_count"] += int(up)
        if up:
            gate = gate_inputs(text, up)
            if not (gate["negative_word"] and gate["any_keyword"]):
                continue
        counts["complaint_count"] += 1
        complaints.append((day, text))
    for start in range(0, len(complaints), 10_000):
        dates, texts = zip(*complaints[start:start + 10_000])
        for day, prediction in zip(dates, flags(texts, models, TOPICS), strict=True):
            daily[day].update(prediction)
    print(f"Game {path.stem} · {len(latest)} reviews · {n-len(latest)} revisions · {len(complaints)} complaints",
          flush=True)
    return [[int(path.stem), day, *(counts[col] for col in COLUMNS[2:])] for day, counts in daily.items()]


def save_counts(stage, coverage, output, workers):
    paths = [stage / f"{app}.csv" for app in coverage.index]
    with ProcessPoolExecutor(max_workers=workers, initializer=load_models) as pool:
        rows = [row for game in pool.map(aggregate, paths) for row in game]
    daily = pd.DataFrame(rows, columns=COLUMNS).sort_values(["appid", "date"])
    checked = daily.groupby("appid").agg(clean_reviews=("review_count", "sum"),
                                         review_first_date=("date", "min"), review_last_date=("date", "max"))
    pd.testing.assert_frame_equal(checked, coverage[checked.columns].sort_index(), check_dtype=False)
    daily.to_csv(output, index=False, compression="gzip", lineterminator="\n", mode="x")
    print(f"Checked all game totals and date ranges. Saved {len(daily):,} game-days.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Original Kaggle ZIP")
    parser.add_argument("output", type=Path, help="New daily.csv.gz path")
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    games = pd.read_csv(ROOT / "outputs/news_coverage.csv").set_index("appid", verify_integrity=True)
    with TemporaryDirectory(dir=args.output.parent) as temp:
        extract(args.source, Path(temp), games.index.astype(str))
        save_counts(Path(temp), games, args.output, args.workers)
