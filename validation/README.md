# How many human judgments did the dashboard recover?

Run from the extracted project root with Python 3.11 or newer. Both checks work offline with the standard library.

```sh
python -I -B validation/verify.py
python -I -B validation/complaints.py
```

The first command verifies the six TF-IDF files and recomputes [results.json](results.json). The [second](complaints.py) checks the saved inputs and compares three filters using the same topic decisions. Neither loads the models. See below for fresh inference.

## Price mentions in full reviews

The [dashboard model](../train_baseline.py#L38-L59) trained on 1,509,088 reviews. It [scored the complete cleaned archive](../score_all.py#L44-L51) of 7,713,853. The earlier [matched comparison](../outputs/MODEL_AND_REPLAY.md#external-human-check-for-price) used 12,000 training reviews per model. The dashboard’s training budget differs.

| SRec sample | Reviews | Games | Human mentions | Flagged | Correct | Missed | False flags | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| All | 200 | 182 | 47 | 50 | 32 | 15 | 18 | .640 | .681 | .660 |
| Outside training titles | 170 | 153 | 42 | 40 | 28 | 14 | 12 | .700 | .667 | .683 |
| Training titles | 30 | 29 | 5 | 10 | 4 | 1 | 6 | .400 | .800 | .533 |
| Outside all archive titles | 156 | 141 | 38 | 37 | 26 | 12 | 11 | .703 | .684 | .693 |

On titles outside training, the dashboard found three more human mentions than the rule while asking a reader to check five more reviews. The F1 difference was **+.034** with a paired 95% interval of **−.022 to +.101**. On all 200 reviews the difference was **+.022 [−.029, +.081]**. Both intervals include zero. We used [the project’s paired bootstrap](../reproduce_results.py), drawing whole games with replacement 10,000 times with seed 42 and reversing the subtraction to show dashboard minus rule.

We reconstructed the split by sorting all 315 eligible Steam IDs and applying the original 80/20 split with seed 42. The 252 training and 63 held-out IDs matched the archived split. The [original baseline](../outputs/baseline_metrics.json) records game counts. SRec lacks review and author IDs. We could not rule out copied text in the full training sample. These are retrospective checks using unchanged weights and a strict probability threshold above 0.5.

**Limits.** SRec labels mentions, including praise. Among 43 Price flags that also passed the [complaint rule](../weak_label.py#L38-L46), 28 had a human Price mention. SRec cannot tell us how many criticized the price. As an exploratory check, the union of bugs and performance found 32 of 57 Technical mentions with 43 flags (F1 .640). SRec also includes operating system and controller support. Neither individual topic has an exact SRec equivalent.

On the 170 reviews outside training titles, the model found **28 of 42** Price mentions in **40** flags. Requiring a downvote kept **12 mentions in 14 flags**. The chart rule kept **25 in 34**. Its text condition therefore added 20 reviews to read, 13 with a confirmed mention. [Frozen SRec decisions](srec.csv) · [Training split](verify.py#L39-L46)

## Four other subjects in SteamGauge

The [original pilot](decisions.csv) retained 179 of 200 human statements from 64 reviews of 19 games. The first applicable exclusion removed one non-English statement, eight from training games, eight with faulty boundaries, one ambiguous subject and three normalized text matches to the 12,000 training reviews. One normalized duplicate pair remains. The [original counts](counts.json) include all exclusions.

Only **24 statements from eight reviews of six games** had one of the four target subjects. The keyword rule, matched TF-IDF and DistilBERT each recovered the same **4 of 24**. The [dashboard model](statements.csv) recovered those same four, two of three bug statements and two of 13 content statements. All methods missed both performance statements and all six difficulty statements. Of the 14 complaints, only one had its subject recovered from the statement alone.

### What reaches the dashboard?

We combined repeated complaints about one subject within a review. This left **eight known review–topic pairs in four complete reviews**. We verified full text against the publisher’s SHA-256 and used each original Steam vote. A topic probability above 0.5 detected four pairs. The [daily chart](../daily_topics.py#L17-L24) also requires a downvote or a topic keyword plus a negative term. **Three of eight pairs passed both checks, all in one review.**

| [Full review](reviews.csv) | Human complaints mapped to project topics | Topic matches | Also passed complaint rule |
|---|---|---|---|
| 90273477 | Balance | None | None |
| 113822297 | Balance, content | None | None |
| 118195822 | Bugs, performance, content | All three | All three |
| 190509477 | Balance, content | Content | None |

Review 190509477 praised and criticized content. Its positive vote and absence of a listed negative word kept the complaint off the chart. Read the source before deciding what to fix.

The [publisher’s categories](https://github.com/Aureliolo/steamgauge/blob/425c31064ce5/crates/steamgauge-core/src/taxonomy.rs#L436-L477) group “Difficulty and balance” and assign crashes to bugs. The project assigns crashes to performance. Primary subjects are incomplete as labels for multi-topic reviews. The four reviews establish neither precision nor overall accuracy.

## Five-topic complaint pilot

We kept the same 179 eligible statements. To the four subjects above we added the publisher’s [“Price and value” and “Monetisation and DLC”](https://github.com/Aureliolo/steamgauge/blob/425c31064ce5/crates/steamgauge-core/src/taxonomy.rs#L502-L539). Our [price keywords](../weak_label.py#L8-L15) include both “refund” and “microtransaction”. This mapped **31 statements in 11 reviews of seven games**. The reader marked 21 as complaints. Counting each topic once per review gave **13 known pairs in nine reviews of five games**.

We verified eight complete reviews by byte count, SHA-256 and statement offsets. They covered 12 pairs. Each method uses the same [topic score above 0.5](check.py#L37-L47). The downvote column requires a negative recommendation. The [chart](../daily_topics.py#L17-L24) accepts a downvote or any topic keyword plus a negative word anywhere in the review.

| Topic | Known pairs | With full text | Model alone | Model + downvote | Chart |
|---|---:|---:|---:|---:|---:|
| Performance | 1 | 1 | 1 | 1 | 1 |
| Bugs | 1 | 1 | 1 | 1 | 1 |
| Balance | 3 | 3 | 0 | 0 | 0 |
| Content | 3 | 3 | 2 | 1 | 1 |
| Price | 5 | 4 | 2 | 1 | 2 |
| **Total** | **13** | **12** | **6** | **4** | **5** |

The model missed six of the 12 pairs. The chart lost one more, content in [190509477](reviews.csv#L4). Its text condition recovered a price complaint in [221794871](complaints.csv#L5) despite the positive vote. The five chart matches came from three reviews. Omitting one complete review at a time changed the chart result from **2/9 to 5/10**. Removing 118195822 alone lost three matches.

Only 81 of 725 bytes survived for [149018409](complaints.csv#L3). Its blank fields mean unknown. Across **all 13 pairs** the model could recover 6 or 7, the chart 5 or 6. The downvote condition gives exactly 4 because the missing review recommended the game. Counting only the publisher’s strict price subject removes four pairs, including the missing one. Two price complaints and one monetisation complaint in 121493643 still count once. The model, downvote and chart totals then become **5/9, 4/9 and 4/9**.

These are matches to known criticisms. A single reader’s primary subjects cannot establish the precision of other flags, overall accuracy or agreement between readers.

## Optional fresh scoring

Use a separate Python 3.11 environment for the saved dashboard models. Only load trusted project files. [Scikit-learn](https://scikit-learn.org/stable/model_persistence.html#security-maintainability-limitations) calls loading across versions “entirely unsupported and inadvisable.” The script checks version and model hashes before loading.

```sh
python -m pip install scikit-learn==1.9.1 numpy==1.26.4 scipy==1.17.1 joblib==1.6.0 pyspark==4.0.1
mkdir -p data
curl -fLsS https://raw.githubusercontent.com/ilos-vigil/steam-review-aspect-dataset/6758afdfdda81ed46611810ba11d07cc1ca3a2e4/dataset/v1/test.csv -o data/srec-v1-test.csv
python -B validation/check.py --srec data/srec-v1-test.csv
```

For SteamGauge, download the three original files from the [pinned release](https://huggingface.co/datasets/Aureliolo/game-review-claims/tree/54a127f6a0f0b108838927ec39e4c58bcc6d7c1e) to a new private folder. The following commands use a POSIX shell. On Windows, save the files without changing their bytes, then run the three Python commands.

```sh
mkdir -p data/gauge
for file in gold.jsonl reviews.jsonl fetch_text.py
do
  curl -fLsS "https://huggingface.co/datasets/Aureliolo/game-review-claims/resolve/54a127f6a0f0b108838927ec39e4c58bcc6d7c1e/$file" -o "data/gauge/$file"
done
python -B validation/prepare_gauge.py data/gauge
python -B validation/check.py --gauge data/gauge
python -B validation/complaints.py --gauge data/gauge
```

[Preparation](prepare_gauge.py) checks the publisher files, then uses its fetcher to request public Steam text. It restores two masked words to heart characters only when the result matches each complete review’s original hash. Do not redistribute the retrieved text. Edits, removals or Steam access failures can prevent a fresh download. The December 15 Steam request failed for game 774361. We ran inference using the previously recovered 200 statements. For three complete complaint reviews we restored only whitespace between published spans. For 118195822 we restored the six original hearts in a saved copy. All four hashes and statement offsets matched. [Fresh scoring](check.py) stops on changed inputs. Use the offline verifier if originals are unavailable.

For the five-topic pilot we recovered three more complete texts from the saved spans and whitespace, verified by publisher hashes, and used one more saved review. The request for 149018409 failed. The last command keeps this pair unscored for comparability. It reads the two publisher JSONL files, `gold-text.jsonl` and the eight required `full/<review_id>.txt` files locally. It rechecks the original four reviews and the [additional price decisions](complaints.csv). Only adding `--write` replaces that CSV after verification.

To rerun the three earlier methods, use the separate [matched-model environment and sample](../outputs/MODEL_AND_REPLAY.md#build-the-two-small-inputs), scikit-learn 1.7.2, PyTorch 2.4.1, transformers 4.44.2 and the original checkpoint under `data/comparison/distilbert`. Run `python -B validation/replay_pilot.py --source data/gauge --out data/pilot-recheck` with a new output path. The script checks 36,000 decisions on the archived 3,000 reviews, then compares all 200 pilot records.

## Sources and adaptations

- Sandy Khosasi, [Steam review aspect dataset](https://srec.ai/blog/steam-review-aspect-dataset), 2024, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The [source](https://github.com/ilos-vigil/steam-review-aspect-dataset/blob/6758afdfdda81ed46611810ba11d07cc1ca3a2e4/README.md) defines Price as “Price of the game or its additional content.” One annotator labeled the aspects. [srec.csv](srec.csv) retains the review position, game, vote and two aspect labels and adds rule inputs and model flags.
- Aureliolo, [Game review claims](https://huggingface.co/datasets/Aureliolo/game-review-claims), 2026, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The publisher describes the gold file as “200 claims labelled by one person.” We retained labels, identifiers and offsets, added exclusions and model flags, and extracted votes and hashes for the nine reviews with known complaints. No review text or author information is distributed here.
