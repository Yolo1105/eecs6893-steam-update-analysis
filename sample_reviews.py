"""Read the complete Kaggle Steam Reviews 2021 CSV from stdin, retaining a small sample."""
import argparse
import csv
import hashlib
import sys
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

FIELDS = ["app_id", "review_id", "language", "review", "timestamp_created",
          "timestamp_updated", "recommended"]
FIRST = datetime(2020, 11, 18, tzinfo=timezone.utc).timestamp()
END = datetime(2020, 12, 19, tzinfo=timezone.utc).timestamp()


def extract(stream, sample, pubg):
    csv.field_size_limit(10_000_000)
    rows = csv.reader(stream, strict=True)
    header = next(rows)
    columns = [header.index(name) for name in FIELDS]
    app, rid, language, text, created, _, _ = columns
    sample.writerow(FIELDS)
    pubg.writerow(FIELDS)
    games = set()
    count = taken = window = 0
    for count, row in enumerate(rows, 1):
        if row[language] != "english" or len(row[text].split(None, 2)) < 3:
            continue
        games.add(row[app])
        # Keep every eligible revision of a selected review for clean.py.
        digest = hashlib.sha256(f"{row[app]}:{row[rid]}".encode()).digest()
        if digest[0] < 2:
            sample.writerow([row[i] for i in columns])
            taken += 1
        if row[app] == "578080" and FIRST <= int(row[created]) < END:
            pubg.writerow([row[i] for i in columns])
            window += 1
    return count, taken, window, games


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=Path("data"))
    args = parser.parse_args()
    target = args.directory
    target.mkdir(parents=True, exist_ok=True)
    names = ["sample.csv", "pubg.csv", "game_ids.txt"]
    if any((target / name).exists() for name in names):
        parser.error("Choose a directory without previous sample files.")
    sys.stdin.reconfigure(encoding="utf-8-sig", newline="")
    with TemporaryDirectory(dir=target) as temp:
        sample, pubg, ids = [Path(temp) / name for name in names]
        with sample.open("w", encoding="utf-8", newline="") as a, pubg.open("w", encoding="utf-8", newline="") as b:
            count, taken, window, games = extract(sys.stdin, csv.writer(a), csv.writer(b))
        print(f"Source {count:,}, sample {taken:,}, PUBG window {window:,}, eligible games {len(games)}")
        if (count, taken, len(games)) != (21_747_371, 60_797, 315) or not window:
            raise ValueError("Incomplete or different archive: expected Kaggle Steam Reviews 2021")
        ids.write_text("".join(f"{appid}\n" for appid in sorted(games, key=int)), encoding="utf-8", newline="\n")
        for path in (sample, pubg, ids):
            path.rename(target / path.name)


if __name__ == "__main__":
    main()
