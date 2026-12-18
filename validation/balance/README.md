# Does “co-op” change the balance score?

**31 of 68 keyword matches disappear.** The [original rule](../../weak_label.py#L8-L15) treats “op” as a possible sign of imbalance. Its [text cleanup](../../weak_label.py#L38-L43) turns “co-op” into “co op”. We removed that two-word phrase from the test rule and kept all eight keywords, including a separate “op” elsewhere. A review with another match still counts.

The two [comparison models](../../outputs/MODEL_AND_REPLAY.md#does-distilbert-transfer-better-to-other-games) made exactly the same predictions on all 3,000 held-out reviews in both columns. Only the reference labels changed. We left the dashboard and training data untouched.

| Model | Flags | Original F1 (68 positives) | Revised F1 (37 positives) | Revised matches | Extra flags | Misses |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| TF-IDF | 122 | 0.579 | 0.302 | 24 | 98 | 13 |
| DistilBERT | 51 | 0.807 | 0.500 | 22 | 29 | 15 |

Both scores fall. DistilBERT still leads on agreement with this rule. Neither rule tells us whether a player actually criticized balance.

## Check the arithmetic offline

Run from the project root with Python 3.11. No packages or downloads are needed.

```sh
python -I -B validation/balance/check.py
```

[check.py](check.py) verifies the [frozen prediction file](../../outputs/test_predictions.csv.gz) by SHA-256. It then uses the 1-based data row positions in [results.json](results.json), excluding the header. It recomputes both sets of counts and scores with the [original scoring code](../../reproduce_results.py#L130-L136). [Scikit-learn](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.f1_score.html) defines F1 as the “harmonic mean of the precision and recall”. Here it equals twice the matches divided by the sum of flags and reference positives.

## Rebuild the exclusions from the original text

Use the [sample build instructions](../../outputs/MODEL_AND_REPLAY.md#build-the-two-small-inputs) through the step that creates `data/model/weak`. This optional check needs PyArrow. It reads only the test sample by game and review key, checks every original balance label, then prints a fresh copy of the saved JSON. Compare the row positions as well as the scores. This folder contains no review text, review IDs or author IDs.

```sh
python -B validation/balance/check.py --source data/model/weak
```
