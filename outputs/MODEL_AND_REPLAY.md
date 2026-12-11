# Topic detection and historical replay

Zeming Liang · EECS 6893 · December 5, 2026 experiments · December 11, 2026 Price analysis

## Does DistilBERT transfer better to other games?

On the same **3,000 reviews from 60 unseen games**, DistilBERT agreed more closely with the keyword labels on four of five topics. The largest gain was on balance. Across topics, precision rose and recall fell. The team's five-topic blind panel awaits human labels. The [independent Price check](#external-human-check-for-price) below uses a separate published dataset. The existing batch scores still use the team's full TF-IDF model.

| Topic | Rule positives | TF-IDF precision | Recall | F1 | DistilBERT precision | Recall | F1 |
|:--|--:|--:|--:|--:|--:|--:|--:|
| Performance | 100 | 0.519 | 0.830 | 0.638 | 0.484 | 0.900 | 0.629 |
| Bugs | 92 | 0.487 | 0.815 | 0.610 | 0.813 | 0.804 | 0.809 |
| Balance | 68 | 0.451 | 0.809 | 0.579 | 0.941 | 0.706 | 0.807 |
| Content | 314 | 0.705 | 0.936 | 0.804 | 0.893 | 0.850 | 0.871 |
| Price | 157 | 0.588 | 0.873 | 0.703 | 0.803 | 0.726 | 0.763 |
| **Macro average** | | **0.550** | **0.853** | **0.667** | **0.787** | **0.797** | **0.776** |

For performance, DistilBERT found 90 of 100 rule positives but also marked 96 reviews with no rule match. A reviewer can tell us whether these are paraphrases or false alarms. The experiment tests **topic mentions**. Neither a keyword hit nor a negative overall vote establishes that the writer disliked that particular aspect.

### What changed between the two models?

Both learned from the same 12,000 reviews. The TF-IDF comparator refits five balanced logistic regressions using unigrams and bigrams. The GPU model fine-tunes [DistilBERT](https://huggingface.co/distilbert/distilbert-base-uncased/tree/12040accade4e8a0f71eabdb258fecc2e7e948be) for two epochs with five binary outputs, batch size 16, learning rate 0.00002 and positive weights estimated on training data. It reads up to 128 tokens. TF-IDF reads the full text. Both use a fixed probability threshold above 0.5.

Fitting and prediction took 0.96 s for TF-IDF and 170.61 s for DistilBERT on an Apple M2 Max. The second time includes loading and saving the checkpoint. These are single-run times. The [published baseline](baseline_metrics.md) used 1,509,088 training reviews and 490,470 test reviews. Its 0.958 macro-F1 is from a different experiment.

| Selection step | Reviews | Games represented |
|:--|--:|--:|
| Kaggle archive scanned | 21,747,371 | 315 |
| English, at least three words, sampled by review ID | 60,797 | 312 |
| After Spark deduplication by game and review ID | 60,438 | 312 |
| Training | 12,000 | 244 |
| Keyword test | 3,000 | 60 |
| Reserved for independent human review | 300 | 43 |

The sampler retains a review when the first SHA-256 byte of `appid:review_id` is 0 or 1. [Spark](../clean.py) selects the latest eligible version. The experiment assigns the sorted universe of 315 games to 252 training and 63 held-out titles using seed 42. PUBG is in the training pool. Its replay tests the system, independently of model evaluation.

Sorting by the same hash and keeping one copy of each normalized text leaves 58,047 distinct texts. The first 300 held-out reviews that fit a spreadsheet cell form the blind panel. The next 3,000 form the rule test. Neither selection uses votes, labels or predictions. Only training-game labels enter fitting. The panel and test can share titles and have separate review keys and texts. Exact normalized copies are removed. Similar wording, shared authors and concentration in popular games remain possible.

[Scores, split IDs, ordered key hashes and versions](model_comparison.json) · [Rule-test predictions and targets](test_predictions.csv.gz) · [Label definitions in code](../weak_label.py)

## Can a replay reproduce the PUBG pilot?

All three runs preserved the ID, original UTC timestamp, date, vote and order of every review. All 31 daily totals matched the batch input. The chart covers **2,218 reviews**, including 1,413 recommendations, from November 18 through December 18, 2020.

| Announcement | Recommended in previous 7 days | Recommended in following 7 days | Change |
|:--|--:|--:|--:|
| Nov 25 · Black Friday promotion and ranked rewards | 208 / 360 (57.78%) | 552 / 761 (72.54%) | +14.76 percentage points |
| Dec 11 · Developer letter on game audio | 240 / 385 (62.34%) | 267 / 496 (53.83%) | −8.51 percentage points |

Each share divides total recommendations by total reviews, excluding the announcement day. Both changes match the [original event results](pubg_two_events.json). Promotions, overlapping announcements and changes in who reviews the game can all affect these observations.

### How quickly does the chart appear?

| Local run | Reviews/s | 95th percentile to saved batch | 95th percentile to visible chart, upper bound |
|:--|--:|--:|--:|
| 1 | 628.5 | 3.40 s | 5.12 s |
| 2 | 635.3 | 3.36 s | 5.73 s |
| 3 | 619.5 | 3.45 s | 5.65 s |
| **Median across runs** | **628.5** | **3.40 s** | **5.65 s** |

A single local Kafka partition received historical IDs, times and votes. Spark then processed the backlog in nine batches of at most 250 records. Throughput divides 2,218 by the time from first send to last successful Parquet write. Each review's save latency ends when its own batch write returns.

The dashboard checks for completed runs once per second. A same-host browser observer waits for the new run ID, daily points and bars, then checks again after two animation frames. Every review shares one chart observation time. The chart delay includes validation, polling and observation overhead. The percentiles use the nearest rank. This small, bounded replay excludes topic inference and does not estimate live Steam traffic or sustained cluster throughput.

[Dashboard screenshot](replay_dashboard.png) · [Daily counts](replay_daily.csv) · [Saved run](replay_metrics.json) · [Three runs](replay_runs.csv) · [Per-record timings](replay_timings.csv.gz)

## Reproduce the experiments

Run from the repository root in a separate environment. The measured run used Python 3.11, JDK 17, Spark 4.0.1, Kafka 4.0.2 and macOS. Use a native filesystem for Spark checkpoints and Parquet writes. With a fresh clone, the [replay page](../pages/Historical_replay.py) works from the small saved files alone.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install 'streamlit==1.50.0' 'plotly==5.24.1' 'pandas>=2.2,<3' 'pyarrow>=18,<24'
python -m streamlit run app.py --server.address 127.0.0.1
```

Choose **Historical replay** in the sidebar. The original app page needs the full batch tables. In the replay page, the newest verified local run takes precedence over the saved pilot. A failed or incomplete run leaves the previous result available.

### Build the two small inputs

Set `JAVA_HOME` to JDK 17 and activate the environment in each terminal. Use new destinations if the sample files already exist. These commands leave the team's full batch tables untouched.

```bash
python -m pip install pyspark==4.0.1 scikit-learn==1.7.2
python sample_reviews.py < data/raw/steam-reviews-2021/steam_reviews.csv
```

If the CSV is unavailable, **replace** the sampler command above with this streamed download. It requires a ZIP-capable `bsdtar` (on macOS use `tar`). The download is about 3.2 GB. The sampler checks the archive counts and writes two small CSVs plus the game IDs.

```bash
set -o pipefail
curl -fLsS 'https://api.kaggle.com/v1/datasets/download/najzeko/steam-reviews-2021' \
  | bsdtar -xOf - steam_reviews.csv | python sample_reviews.py
```

```bash
spark-submit --master 'local[4]' explore.py --input data/sample.csv --parquet data/model/raw --outputs data/model/stats
spark-submit --master 'local[4]' clean.py --input data/model/raw --output data/model/clean
spark-submit --master 'local[4]' weak_label.py --input data/model/clean --output data/model/weak --stats data/model/weak.md
spark-submit --master 'local[2]' explore.py --input data/pubg.csv --parquet data/pilot/raw --outputs data/pilot/stats
spark-submit --master 'local[2]' clean.py --input data/pilot/raw --output data/pilot/clean
python -m unittest discover -s tests -v
```

### Train or regenerate the blind panel

```bash
python model_comparison.py panel --input data/model/weak
python -m pip install 'torch>=2.4,<3' transformers==4.44.2 safetensors
python model_comparison.py train --input data/model/weak --save-model \
  --output data/comparison/model_comparison.json
```

The first command creates `data/comparison/blind.csv` without a GPU. Training uses CUDA, Apple MPS or CPU, in that order. It downloads the pinned base model. For an offline copy, pass `--base PATH` with its tokenizer, config and matching safetensors file. The new predictions and trained model stay in `data/comparison/`. Hardware and library versions can affect predictions.

### Finish the human test

1. Reviewer A labels all 300 rows. Reviewer B independently labels the first 60. Neither should consult predictions, keyword rules or votes. Keep both original sets of answers.
2. Use one binary label per topic. Mark 1 for a mention, including praise, criticism or a neutral statement. Mark 0 for absence. Several topics or none can apply. Performance includes slowdowns and crashes. Bugs include defects and cheating. Balance covers fairness and matchmaking. Content covers variety, modes and repetition. Price covers cost and value.
3. Match the shared rows by `appid` and `review_id`. Record disagreements before discussing them. Export the agreed 300 rows as `data/agreed.csv` in UTF-8, preserving the five headers and both keys. The text column is optional.
4. After labeling, score the frozen predictions from this report. No model download or retraining is needed.

```bash
mkdir -p data
gzip -dc outputs/reserved_predictions.csv.gz > data/published_predictions.csv
python model_comparison.py score --labels data/agreed.csv \
  --predictions data/published_predictions.csv --report outputs/model_comparison.json
```

The scorer checks the predictions hash, every key and all 1,500 decisions. It rejects blanks, duplicates and mismatched runs. It writes `outputs/human_comparison.json` only after validation. To score a new training run, pair its predictions with its own report. Check support for rare topics before interpreting macro-F1. Keep the review text and individual answers outside Git.

### Replay and measure the dashboard

To replay the 2,218 published votes with local row keys, start with the [packaged pilot](SCALE_REPLAY.md#run-the-packaged-pilot). The procedure below uses the original-ID pilot and adds browser timing.

Start a dedicated [Kafka 4.0.2 broker](https://kafka.apache.org/40/getting-started/quickstart/) on loopback. For a fresh binary installation, set `KAFKA_HOME` to the extracted directory. Use unused ports and a fresh data path. Format the broker **once**.

```bash
mkdir -p data/kafka
sed -e 's/localhost:909/127.0.0.1:1909/g' \
    -e 's@//:909@//127.0.0.1:1909@g' \
    -e 's@^log.dirs=.*@log.dirs=data/kafka/logs@' \
    "$KAFKA_HOME/config/server.properties" > data/kafka/server.properties
ID=$("$KAFKA_HOME/bin/kafka-storage.sh" random-uuid)
"$KAFKA_HOME/bin/kafka-storage.sh" format --standalone -t "$ID" -c data/kafka/server.properties
"$KAFKA_HOME/bin/kafka-server-start.sh" data/kafka/server.properties
```

Keep Streamlit open. To time the chart, run the optional observer on the same host with Chrome installed. Wait for `READY` before starting the replay in a separate terminal. Without the observer, the replay still measures time to storage.

```bash
python -m pip install kafka-python==2.2.15 playwright
python tests/observe_replay.py --channel chrome
```

```bash
spark-submit --master 'local[2]' \
  --packages org.apache.spark:spark-sql-kafka-0-10_2.13:4.0.1 \
  replay.py --port 19092 --input data/pilot/clean --appid 578080 --limit 2218
```

Each run creates a unique topic, removes it after consumption and writes to `data/replays/<topic>/`. A successful run includes `reviews/`, `daily/`, `checkpoint/`, `metrics.json` and `timings.csv`. The observer adds `dashboard_latency.json`. Restart with a fresh run after a failure. Stop the local services with Ctrl-C.

## Method references

- [Steam Reviews 2021](https://www.kaggle.com/datasets/najzeko/steam-reviews-2021) supplies text, votes and timestamps.
- [scikit-learn](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.precision_recall_fscore_support.html) defines the macro average as the “unweighted mean” across labels.
- [Spark 4.0.1](https://spark.apache.org/docs/4.0.1/streaming/apis-on-dataframes-and-datasets.html) explains that the available-now trigger will “process all the available data and then stop on its own.” Match the [Kafka connector](https://spark.apache.org/docs/4.0.1/streaming/structured-streaming-kafka-integration.html) to the installed Spark release.

## External human check for Price

We selected Price before scoring because its definition aligns across datasets. The May 2024 SRec test split contains 200 English reviews from 182 games, with 47 human-labeled Price mentions. SRec defines Price as “Price of the game or its additional content.” Sandy Khosasi writes, “I am the only annotator for this dataset.” The author selected reviews by length, helpfulness, game popularity and genre. [SRec dataset, definitions and CC BY 4.0 license](https://github.com/ilos-vigil/steam-review-aspect-dataset/blob/6758afdfdda81ed46611810ba11d07cc1ca3a2e4/README.md)

| Method | True positives | False positives | Missed positives | True negatives | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Keyword rule | 29 | 15 | 18 | 138 | 0.659 | 0.617 | **0.637** |
| Matched TF-IDF | 36 | 49 | 11 | 104 | 0.424 | **0.766** | 0.545 |
| Frozen DistilBERT | 21 | 18 | 26 | 135 | 0.538 | 0.447 | 0.488 |

The rule scored highest on human Price mentions. TF-IDF found the most mentions and raised 49 false alarms. DistilBERT missed 26 of the 47 mentions. DistilBERT led TF-IDF on the original weak Price label (F1 0.763 versus 0.703). Their ranking reversed on these human annotations. This check covers one topic and one annotator. [Full counts and overlap checks](external_price.json)

All 200 rows remained after screening for duplicate normalized text within SRec and matches to the 12,000 training reviews. Training and SRec shared 29 games covering 30 test reviews. SRec supplies game IDs only. Review identity and author overlap remain unknown. We used the original review text and the unchanged rule. We reconstructed TF-IDF on its original training rows and applied the saved DistilBERT checkpoint at 128 tokens. Both learned models predicted Price when its probability was strictly above 0.5. Each method reproduced all 3,000 archived Price decisions before scoring SRec. [Evaluator](../evaluate_external_price.py)

### Does the result hold on games outside training?

Removing those 30 reviews leaves **170 reviews from 153 games**, including **42** human-marked Price mentions. This retrospective check uses the same predictions and threshold.

| Method | Reviews flagged | True positives | False positives | Missed positives | True negatives | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Keyword rule | 35 | 25 | 10 | 17 | 118 | 0.714 | 0.595 | **0.649** |
| Matched TF-IDF | 70 | 33 | 37 | 9 | 91 | 0.471 | **0.786** | 0.589 |
| Frozen DistilBERT | 31 | 18 | 13 | 24 | 115 | 0.581 | 0.429 | 0.493 |

The TF-IDF queue took 35 more reviews to check and found eight more true mentions in total. The rule's F1 lead was **+0.060**. Its paired 95% percentile interval was **−0.057 to +0.176**, so either method could lead within this uncertainty. The sample reflects one annotator and the author's review selection. Independent human ratings of the other four project topics remain open.

For the interval, sort the 153 numeric Steam app IDs. Use Python's `random.Random(42).choices` to draw 153 games with replacement, 10,000 times. For each draw, include every review of each selected game, including repeated selections. Pool the counts for both methods on those same reviews, then subtract TF-IDF F1 from rule F1. Take the 2.5th and 97.5th percentiles by linear interpolation at zero-based position `(10000 − 1) × p`. [Calculation](../reproduce_results.py) · [Paired bootstrap method](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.bootstrap.html)

### Recompute the tables offline

In the extracted project, run `python -I reproduce_results.py` with Python 3.11 or newer. The program joins the frozen predictions to the human reference by the original 1-based test row and checks game membership against the published training split. It also recomputes the main event rates, matched five-topic scores and historical replay medians. [Frozen Price decisions](external_price_decisions.csv) · [Human Price reference](external_price_reference.csv) · [Project training split](model_comparison.json)

The reference is adapted from Sandy Khosasi, *Steam review aspect dataset* (2024), under CC BY 4.0. It keeps only the Steam app ID and original binary Price label, adding the CSV row position. The full original test CSV has SHA-256 `67bc672a2d7f1a11eb12f7f9ecbd02c6d13a93be17090fff419d18673e323bfb`. [Author’s dataset](https://srec.ai/blog/steam-review-aspect-dataset) · [Pinned original test CSV](https://github.com/ilos-vigil/steam-review-aspect-dataset/blob/6758afdfdda81ed46611810ba11d07cc1ca3a2e4/dataset/v1/test.csv) · [CC BY 4.0 license](https://creativecommons.org/licenses/by/4.0/)

### Re-run the three methods

For fresh model predictions, use the model environment above, its `data/model/weak` table and `data/game_ids.txt`, and the original saved checkpoint under `data/comparison/distilbert`. These local model inputs are outside Git. Download the pinned original SRec test CSV for this step.

```bash
mkdir -p data
curl -fLsS https://raw.githubusercontent.com/ilos-vigil/steam-review-aspect-dataset/6758afdfdda81ed46611810ba11d07cc1ca3a2e4/dataset/v1/test.csv -o data/srec-v1-test.csv
python evaluate_external_price.py data/srec-v1-test.csv --output data/external_price_check.json
```

The evaluator verifies the external file, training and test identities, frozen weights and archived decisions. It checks all 200 saved decision rows against its own predictions, then writes aggregate counts and metrics. To save a separate decision file, pass `--decisions data/external_price_check.csv` with a new filename. Training and threshold selection used zero SRec rows.
