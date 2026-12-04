"""Split a multiline CSV on record boundaries for parallel Spark reading."""
import argparse
import csv
from itertools import chain, islice
from pathlib import Path
import shutil
import tempfile


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("target", type=Path)
    parser.add_argument("--rows-per-part", type=int, default=400_000)
    args = parser.parse_args()
    if args.rows_per_part < 1 or args.target.exists():
        parser.error("Choose a positive partition size and a new target directory.")
    args.target.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=".csv-shards-", dir=args.target.parent))
    try:
        csv.field_size_limit(10_000_000)
        with args.source.open(encoding="utf-8-sig", newline="") as stream:
            rows = csv.reader(stream, strict=True)
            header = [name or f"_c{index}" for index, name in enumerate(next(rows))]
            part = 0
            for first in rows:
                with (stage / f"part-{part:04d}.csv").open("w", encoding="utf-8", newline="") as output:
                    writer = csv.writer(output)
                    writer.writerow(header)
                    writer.writerows(chain((first,), islice(rows, args.rows_per_part - 1)))
                part += 1
                print(f"CSV part {part}", flush=True)
        if part == 0:
            raise ValueError("The CSV contains no reviews.")
        stage.rename(args.target)
    finally:
        if stage.exists():
            shutil.rmtree(stage)


if __name__ == "__main__":
    main()
