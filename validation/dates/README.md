# Announcement days and ordinary days

**A new comparison with the same eligibility rules on both sides.** At 30 reviews per week the average game had 2.66 percentage points more alerts on announcement days. At 50 the gap was 2.14 points. Restricting the analysis to isolated announcement dates gave wider intervals that include zero. These alerts can help studios choose what to investigate. The comparison cannot identify which post caused a change.

## Check the results offline

From the project root, run the following in Python 3.11 with NumPy, pandas and SciPy installed. The two compressed tables contain game IDs, dates, counts and test results. They omit review text, review IDs and player IDs.

```sh
python -B validation/dates/compare.py
python -B validation/dates/match.py
```

The first script reads [daily counts](daily.csv.gz), [announcement dates](../../outputs/event_impact.csv), [game coverage](../../outputs/news_coverage.csv) and the [original ordinary-day totals](../../outputs/false_alert_rate.csv). It recalculates the tests and checks every [date row](dates.csv.gz) and [group result](results.json). Add `--out new-folder` to write a separate copy. The [second script](match.py) uses those saved date rows to recompute [matched results](matching.json). Only `match.py --write` replaces that JSON. Tested with NumPy 2.1.1, pandas 2.2.2 and SciPy 1.15.3.

## What qualifies

1. For each game, use the interval from its first review plus seven days to its last review minus seven days, inclusive. Require at least one eligible review on the center day. Exclude that day from both weekly measurements.
2. An announcement day is any recorded post date for that game. An ordinary day must be more than seven days from **every** recorded post date, including those excluded later. Use every qualifying ordinary date. An isolated announcement day has no **other date** with a recorded announcement in either week. A single day can contain several posts.
3. At each threshold, both weeks must contain at least 30 or at least 50 reviews. Compare the average daily complaint share, plus five topic shares. Each daily share divides the relevant complaint count by all eligible reviews that day. Omit days with no reviews. Require at least one finite two-sided Welch test. [SciPy](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.ttest_ind.html) specifies “If False, perform Welch’s t-test” for `equal_var`.
4. Follow [the original screen](../../event_impact.py#L17-L49). An alert needs an absolute change of at least five percentage points and p below 0.05 on the same measure. Either direction counts. These are six exploratory tests without a multiple-testing adjustment.
5. Within each game, subtract the ordinary alert rate from the announcement alert rate. Average these differences with equal weight per game. [Resample whole games](../../report_sensitivity.py#L37-L57) in numeric app ID order with replacement 20,000 times, keeping the two rates together. Reset NumPy's generator to seed 42 for each group. Report the 2.5th and 97.5th percentiles. All games in each row contribute to both groups.

| Reviews per week | Announcement dates | Games | Announcement alerts / days | Ordinary alerts / days | Average gap in points | 95% interval |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 30 | All eligible | 50 | 778 / 5,337 | 5,094 / 57,045 | +2.66 | +0.68 to +4.92 |
| 50 | All eligible | 50 | 748 / 5,089 | 4,619 / 51,047 | +2.14 | +0.09 to +4.44 |
| 30 | Isolated | 50 | 115 / 905 | 5,094 / 57,045 | +2.59 | −0.15 to +5.70 |
| 50 | Isolated | 50 | 107 / 835 | 4,619 / 51,047 | +2.39 | −0.30 to +5.45 |
| 30 | Below the 500-post cap | 42 | 420 / 2,984 | 4,481 / 51,660 | +2.48 | +0.15 to +5.16 |
| 50 | Below the cap | 42 | 392 / 2,791 | 4,021 / 45,846 | +1.84 | −0.54 to +4.56 |
| 30 | Isolated, below the cap | 42 | 78 / 728 | 4,481 / 51,660 | +1.90 | −1.15 to +5.53 |
| 50 | Isolated, below the cap | 42 | 70 / 661 | 4,021 / 45,846 | +1.63 | −1.35 to +5.20 |

The counts pool dates. The average gap gives each game equal weight. For example, the first row compares mean game rates of 12.26% and 9.61%. The intervals describe variation across these games. Windows can share reviews, games can share players, dates can differ by season or game age, and the post history can be incomplete.

## Matching by game, month and review volume

Among dates passing `eligible_30`, the two weeks combined had a median of 488 reviews around announcements and 310 around ordinary dates. We first compared each announcement with the mean ordinary alert rate for the same game, year and month. Only 2,087 announcements had such a comparison. Of these, 1,492 had an ordinary date at least 15 days away, so the two windows in a pair shared no days.

For each of those announcements, [choose the ordinary date](match.py#L68-L86) with the smallest ratio of larger to smaller prior-week count, up to 1.20. Break ties by earlier ordinary date. A date can serve several announcements. After eligibility, neither alerts nor subsequent volume guide this choice. We also tighten the ratio to 1.10. A separate descriptive check requires both weekly ratios to be at most 1.20 before choosing by prior volume. News could itself affect later volume, so that last check selects on a possible response.

| Comparison | Games | Announcement alerts / dates | Ordinary alerts / dates | Distinct ordinary dates | Gap in points [95% interval] | Same announcements, all months |
|---|---:|---:|---:|---:|---:|---:|
| Same month | 50 | 279 / 2,087 | 1,067 / 10,666 | 10,666 | +1.39 [−0.91, +3.71] | +1.79 |
| Prior week ≤1.20 | 49 | 71 / 589 | 55 / 589 | 528 | +1.24 [−5.12, +6.77] | +1.66 |
| Prior week ≤1.10 | 49 | 49 / 412 | 36 / 412 | 379 | +0.99 [−5.93, +7.47] | +0.98 |
| Both weeks ≤1.20 | 42 | 18 / 240 | 19 / 240 | 218 | −2.11 [−8.97, +3.68] | −3.62 |

The month row counts each available ordinary date once. Paired rows count each use. [Average the contrasts](match.py#L15-L38) within games, then equally across games using the same whole-game bootstrap as above. The last column keeps the selected announcements but uses each game's ordinary rate across all months. Selection alone changes the gap. All four intervals include zero.

With the 1.20 prior-week rule, prior medians moved from 220 vs 150 to 168 vs 168. The median difference within a pair was 5.43% of the smaller count. Afterward, medians were 209 vs 171 and the median mismatch was 36.84%. The [standardized mean difference](https://kosukeimai.github.io/MatchIt/articles/assessing-balance.html) in log volume fell from .322 to .0002 for the prior week and from .436 to .201 for the following week. For each week we divide the difference in mean log counts by the fixed sample standard deviation among all 5,337 announcements. These diagnostics pool dates in the same way as the table counts. Only 11% of announcements found a primary match. Other pairs can still share reviews.

## Trace a date

[dates.csv.gz](dates.csv.gz) contains 5,878 announcement days and 61,909 ordinary candidates. Filter on `eligible_30` or `eligible_50`, group by `announcement` and count the matching `alert_30` or `alert_50`. Use `nearby_dates == 0` for isolation and `capped == False` to drop the eight games that reached the cap. The table retains excluded announcement days to check the original screen. An alert on an excluded date never enters a new rate.

The table includes calendar eligibility, center and weekly review counts, observed days per week, signed changes, p-values and the number of finite tests. A blank p-value means no valid test. Of 5,510 announcement dates inside the margins, 5,499 had a center-day review. At 30, volume left 5,337 announcement dates and 57,067 ordinary dates. All 5,337 announcement dates and 57,045 ordinary dates had a finite test. At 50, volume left 5,089 and 51,048. One ordinary date lacked a finite test.

## Keep the historical comparison separate

The archived study counted 786 alerts in 5,878 announcement days and 222 in 2,500 sampled ordinary days. Only the 50 game totals survive for the latter. Their exact dates remain unknown. Of the 786 alerts, 671 had another announcement date in one of the two weeks. Keeping the archived ordinary rates fixed and applying only the calendar margins gives 778 / 5,510 and a +2.95 point gap [0.43, 5.64]. Also requiring isolation leaves 115 / 993 and +2.92 points [−0.37, 6.56]. Removing capped games leaves 78 / 816 and +1.77 points [−1.79, 5.90]. The new sample above also applies the center-day, volume and test rules to both groups.

## Rebuild from the review archive

Use the original [Kaggle ZIP](https://www.kaggle.com/datasets/najzeko/steam-reviews-2021) containing `steam_reviews.csv` (8,171,787,229 bytes, CRC32 `18ca39fb`). The ZIP used here has SHA-256 `9733048d4fe53861a2a819b96b072a15bfc326cfd96d8e1e5c680908c68adc96`. In the same Python 3.11 environment, add the packages below. Only load trusted weights. [Scikit-learn](https://scikit-learn.org/stable/model_persistence.html#security-maintainability-limitations) calls loading across versions “entirely unsupported and inadvisable.”

```sh
python -m pip install numpy==2.1.1 pandas==2.2.2 scipy==1.15.3 scikit-learn==1.9.1 joblib==1.6.0 pyspark==4.0.1
python -B validation/dates/rebuild.py source.zip new-daily.csv.gz --workers 2
python -B validation/dates/compare.py --daily new-daily.csv.gz
```

[rebuild.py](rebuild.py) streams the 21,747,371 records, checks the 50 highest raw review counts among 315 games and uses temporary files beside the new output. It retains the latest eligible English version with at least three words per game and review ID. It stops on missing IDs or conflicting versions with the same update time. The project’s [word list module](../../weak_label.py#L8-L15) imports PySpark. No Spark cluster is required.

Downvotes pass the complaint filter. A recommendation passes only with both a topic term and a negative term. The [existing scorer](../check.py#L37-L54) evaluates only those 840,140 complaints, using the hash-checked frozen vectorizer and classifiers. A topic probability must exceed 0.5 after conversion to float32. The 100,344 daily rows cover 4,860,125 cleaned reviews. All 50 date ranges and totals match. All 5,878 historical windows agree on both weekly volumes, six changes and p-values (absolute tolerance 1e−10), six topic or overall flags and the combined alert.

## Peer comparison in the video

Pool recommendation votes for December 4–10 and December 12–18, 2020 UTC, omitting December 11. PUBG (578080) moved from 240 / 385 to 267 / 496, down 8.51 points. Siege (359550) moved from 1,331 / 1,549 to 999 / 1,149, up 1.02 points. Siege had its [own patch notes](../../outputs/event_impact.csv#L3069) on December 17 and a [reputation system post](../../outputs/event_impact.csv#L3852) on December 18. Its trend provides context. Those events prevent treating it as an unaffected control.
