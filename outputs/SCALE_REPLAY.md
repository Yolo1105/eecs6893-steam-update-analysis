# Bounded PUBG replay at two input sizes

## Run the packaged pilot

The source ZIP and checkout include [2,218 PUBG votes in a 17 KB Parquet file](../examples/pubg-pilot-votes.parquet). From the extracted project root, follow [local broker setup](#start-a-local-broker) once. It sets `REPLAY_REPO` to the project path, activates the Python environment and starts Kafka. In that same terminal, run:

```bash
spark-submit --master 'local[2]' \
  --packages org.apache.spark:spark-sql-kafka-0-10_2.13:4.0.1 \
  "$REPLAY_REPO/replay.py" --input "$REPLAY_REPO/examples/pubg-pilot-votes.parquet" \
  --port "$REPLAY_PORT" --limit 2218 --batch-size 250
```

The five columns are the game ID, a local row key (`review_id`), the original UTC creation time, the original Boolean vote and the UTC date. Keys run from `0001` to `2218` in the original replay order (creation time, then Steam review ID for ties). All 2,218 times in this pilot were distinct. Each run checks the local keys, order, timestamps and votes written to disk. It prints its own timing and saves `metrics.json` and the daily Parquet table under a new `data/replays/` directory in the working folder. The full Steam archive is only needed to regenerate the original-ID inputs.

A December 11 run of the packaged input wrote **2,218 rows in nine batches**, with **1,413 recommendations and 805 downvotes**. Readback matched the original times and votes and all **31** archived UTC daily counts, recommendation counts and rates. First send to last save took **3.473 s** in this single run. After checking the result, stop the dedicated broker with `kill "$broker_pid"`. [Archived daily totals](replay_daily.csv) · [How the replay checks each row](../replay.py)

## December 10 batch-size comparison

On one Mac, 4,083 real PUBG reviews took **3.631 seconds** to reach storage with a limit of 250 records per batch. Raising the limit to 1,000 reduced that time to **1.643 seconds**. The same reviews and daily vote counts reached disk in both cases. Each result below is the median of three measured runs.

| Case | Reviews | Batch limit | Actual batches | First send to last save (s) | Reviews/s | Per-review p95 to storage (s) |
|---|---:|---:|---:|---:|---:|---:|
| A · pilot | 2,218 | 250 | 9 | 2.312 | 959.5 | 2.166 |
| B · expanded | 4,083 | 250 | 17 | 3.631 | 1,124.6 | 2.782 |
| C · expanded | 4,083 | 1,000 | 5 | 1.643 | 2,485.2 | 0.793 |

At a fixed limit of 250, 84% more reviews took 57% more elapsed time. With the expanded input held fixed, the 1,000-record limit yielded 2.21 times the median throughput. The query creates a Parquet batch for every trigger. The higher limit reduced the number of batch writes from 17 to five. This experiment measures the combined effect of scheduling and saving those batches. [Nine individual runs](scale_replay.csv) · [Replay implementation](../replay.py)

## Which reviews were measured?

Both inputs use app ID 578080 from the same Steam Reviews 2021 archive. The pilot contains the 2,218 cleaned English reviews in the November 18–December 18, 2020 window. The other source contains the 1,877 cleaned PUBG records retained by the project's deterministic all-date sample. The sampler selects the first SHA-256 byte of `appid:review_id` below 2, after filtering for English and at least three words. The cleaner retains the latest eligible revision of each ID. [Kaggle source](https://www.kaggle.com/datasets/najzeko/steam-reviews-2021) · [Selection](../sample_reviews.py) · [Cleaning](../clean.py)

The two sets share 12 IDs. Their UTC times, dates and votes agreed for every shared ID. Taking the union adds 1,865 reviews. The expanded set contains 2,467 recommendations across 813 observed UTC days, March 23, 2017 through January 20, 2021. The pilot contains 1,413 recommendations across 31 days. The recorded inputs also matched the two source CSVs by ID, creation time and vote.

| Input | SHA-256 |
|---|---|
| Generated `data/pubg.csv` | `9445376020f720c0831b9e923442d1f1de65a22ff583b64804efdc485642a7b7` |
| Generated `data/sample.csv` | `5e8f0a736f8bd1df8f6451834af5b22338cabfc63310f1a844b0e4daac361677` |
| Pilot ordered replay records | `db39413a5872273d0db9aaa486a6c11f59daa9891b845738c3025c0fdc153abb` |
| Expanded ordered replay records | `4baf542e8e3d5298bb65985442beb9502822b6ce305428ab85b47a15af3c8720` |
| Packaged pilot Parquet file, with local keys | `78e6d100a09e08dfa709133d4ba14f9710150c1bf20528b177259481829f60aa` |

For the record hashes, sort by integer creation time in microseconds, then review ID as a string. Hash UTF-8 rows consisting of app ID, review ID, UTC epoch microseconds, vote as 0 or 1, and ISO date, separated by single tabs with LF after each row. These hashes cover the data that define the replay and are independent of Parquet file names.

## Timing and verification

The December 10, 2026 experiment used one loopback Kafka 4.0.2 KRaft broker, one partition per fresh topic, and one Spark 4.0.1 JVM with two local worker threads and a 1 GiB driver heap. The machine used an Apple M2 Max, 12 CPU cores, 64 GiB RAM, macOS 26.0, JDK 17.0.20.1 and Python 3.11.3. Checkpoints and Parquet writes used an external SSD-backed APFS volume. One 2,218-review warm-up was excluded. The subsequent three blocks used A–B–C, B–C–A and C–A–B, so each case occupied each position within a block once.

The producer timestamp is captured immediately before sending each review. Latency ends when the Parquet write for that review's batch returns. Throughput divides the review count by the time from the first send to the last successful write. The job publishes the full backlog before the streaming query starts. Per-run storage p95 uses the nearest rank. Independent readback checked all 31,152 saved records across nine runs, including order, offsets, app and review IDs, UTC timestamps, dates and votes. It checked all 4,971 saved daily rows, per-batch counts, and recomputed throughput and p95 from the timing files. Spark defines the batch option as a “Rate limit on maximum number of offsets processed per trigger interval.” [Spark Kafka integration](https://spark.apache.org/docs/4.0.1/streaming/structured-streaming-kafka-integration.html)

These results cover bounded, preloaded, single-partition history on one workstation. They exclude daily aggregation, verification, model inference, live Steam traffic and dashboard rendering. Three warm runs per setting give descriptive timings. The earlier December 5 pilot and browser upper bounds use a separate procedure. [Earlier measurements](MODEL_AND_REPLAY.md#how-quickly-does-the-chart-appear)

## Start a local broker

Use Bash, Python 3.11, JDK 17 and the extracted Kafka 4.0.2 binary distribution. Set `JAVA_HOME` and `KAFKA_HOME` to their absolute installation paths. The first setup needs the Python packages and Spark's matching Kafka connector, either cached or downloadable. From the project root, choose a writable native filesystem for the temporary working directory and two unused loopback ports. [Apache Kafka quickstart](https://kafka.apache.org/40/getting-started/quickstart/) · [Kafka 4.0.2 archive checksum](https://archive.apache.org/dist/kafka/4.0.2/kafka_2.13-4.0.2.tgz.sha512) · [Spark 4.0.1 connector](https://spark.apache.org/docs/4.0.1/streaming/structured-streaming-kafka-integration.html#deploying)

```bash
export REPLAY_REPO="$(pwd -P)" REPLAY_PORT=39192 CONTROLLER_PORT=39193
BENCH_DIR="$(mktemp -d "${TMPDIR:-/tmp}/steam-replay.XXXXXXXX")"
cd "$BENCH_DIR"
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install pyspark==4.0.1 kafka-python==2.2.15
export PYTHONPATH="$REPLAY_REPO" PYSPARK_PYTHON="$VIRTUAL_ENV/bin/python"
export SPARK_LOCAL_IP=127.0.0.1 SPARK_LOCAL_DIRS="$PWD/spark-local"
export LOG_DIR="$PWD/broker-app-logs" KAFKA_HEAP_OPTS='-Xms256m -Xmx512m'
mkdir -p "$SPARK_LOCAL_DIRS" "$LOG_DIR"
sed -e "s@localhost:9092@127.0.0.1:$REPLAY_PORT@g" -e "s@//:9092@//127.0.0.1:$REPLAY_PORT@g" \
    -e "s@localhost:9093@127.0.0.1:$CONTROLLER_PORT@g" -e "s@//:9093@//127.0.0.1:$CONTROLLER_PORT@g" \
    -e "s@^log.dirs=.*@log.dirs=$PWD/kraft-logs@" \
    "$KAFKA_HOME/config/server.properties" > server.properties
"$KAFKA_HOME/bin/kafka-storage.sh" format --standalone \
    -t "$("$KAFKA_HOME/bin/kafka-storage.sh" random-uuid)" -c server.properties
"$KAFKA_HOME/bin/kafka-server-start.sh" server.properties > broker.log 2>&1 &
broker_pid=$!
```

When `broker.log` shows `Kafka Server started`, run the [packaged pilot command](#run-the-packaged-pilot) in the same terminal.

## Reproduce the nine benchmark runs

The December 10 comparison used original Steam review IDs and two archive-derived inputs. First [build both inputs](MODEL_AND_REPLAY.md#build-the-two-small-inputs) in the repository. Use the dedicated broker and temporary directory from the setup above. Save the following as `measure.py` there. It calls the original `replay.py` from revision `bc4d7bc934f04fe2eb3d8b8ec2772d2e72f6b76a` (file SHA-256 `2c8ff235d409b55b0b5363df344d991e0a823994d40bf3d17379255aa7978ca4`).

```python
import json
import os
from argparse import Namespace
from pathlib import Path
from replay import replay
from reviews import spark_session

root = Path(os.environ["REPLAY_REPO"])
port = int(os.environ.get("REPLAY_PORT", "39192"))
spark = spark_session("Bounded historical PUBG replay benchmark")
spark.sparkContext.setLogLevel("ERROR")
try:
    columns = ["appid", "review_id", "created_at", "recommended", "review_date"]
    def load(group):
        return (spark.read.parquet(str(root / f"data/{group}/clean"))
                .where("appid = 578080").select(*columns))

    pilot, sample = load("pilot"), load("model")
    union = pilot.unionByName(sample).distinct()
    assert (pilot.count(), sample.count(), union.count(),
            union.select("review_id").distinct().count()) == (2218, 1877, 4083, 4083)
    for name, frame in [("pilot", pilot), ("union", union)]:
        frame.coalesce(1).write.parquet(f"inputs/{name}")

    cases = {"A": ("pilot", 2218, 250), "B": ("union", 4083, 250),
             "C": ("union", 4083, 1000)}
    sequence = ["A", "A", "B", "C", "B", "C", "A", "C", "A", "B"]
    results = Path("data/replays")
    with open("run-order.jsonl", "x") as order:
        for index, case in enumerate(sequence):
            name, n, batch = cases[case]
            before = set(results.glob("*/metrics.json"))
            args = Namespace(input=Path("inputs") / name, appid=578080,
                             limit=n, batch_size=batch, port=port, timeout=180)
            replay(spark, args)
            receipt, = set(results.glob("*/metrics.json")) - before
            metrics = json.loads(receipt.read_text())
            assert metrics["reviews"] == n
            order.write(json.dumps({"index": index, "case": case,
                                    "metrics": str(receipt)}) + "\n")
            order.flush()
            print("RUN", index, case, n, metrics["reviews_per_second"],
                  metrics["p95_latency_ms"], flush=True)
finally:
    spark.stop()
```

```bash
cat > ivy.xml <<'XML'
<ivysettings><settings defaultResolver="central"/><resolvers><ibiblio name="central" m2compatible="true" root="https://repo.maven.apache.org/maven2/"/></resolvers></ivysettings>
XML
spark-submit --master 'local[2]' --driver-memory 1g \
    --conf spark.ui.enabled=false --conf spark.driver.bindAddress=127.0.0.1 \
    --conf "spark.sql.warehouse.dir=$PWD/warehouse" --conf "spark.jars.ivy=$PWD/ivy-cache" \
    --conf "spark.jars.ivySettings=$PWD/ivy.xml" \
    --packages org.apache.spark:spark-sql-kafka-0-10_2.13:4.0.1 measure.py
kill "$broker_pid"
```

Each entry in `run-order.jsonl` identifies a run directory containing its per-record timings, Parquet review batches, UTC daily totals and streaming checkpoint. To summarize a fresh run, use the following command in the working directory. The input counts, record hashes, votes and daily totals should match. Times will vary.

```bash
python - <<'PY'
import json
from collections import defaultdict
from pathlib import Path
from statistics import median
cases = defaultdict(list)
for line in Path("run-order.jsonl").read_text().splitlines():
    entry = json.loads(line)
    if entry["index"]:
        m = json.loads(Path(entry["metrics"]).read_text())
        assert m["daily_parity"] and m["ordered_review_parity"]
        cases[entry["case"]].append([m["elapsed_seconds"], m["reviews_per_second"],
                                    m["p95_latency_ms"] / 1000])
for case, triplets in sorted(cases.items()):
    assert len(triplets) == 3
    print(case, *(round(median(values), 3) for values in zip(*triplets)))
PY
```
