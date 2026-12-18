# Large-Scale Analysis of Player Feedback Around Game Updates on Steam

**EECS 6893 final project · Project ID 202612-33**

**Team:** Mohan Lu (ml5529), Zeming Liang (zl3688), Yingfu Xu (yx2995)

**Video:** [Project presentation](https://www.youtube.com/watch?v=PDkvZmjtuG8)

**Report:** [Final report (PDF)](docs/report.pdf)

This project studies how player feedback changes around official Steam game announcements. Its fixed review source is Kaggle's [Steam Reviews 2021](https://www.kaggle.com/datasets/najzeko/steam-reviews-2021) (`najzeko/steam-reviews-2021`), with 21,747,371 raw reviews and 7,713,853 cleaned English reviews across the full dataset; 4,860,125 cleaned reviews belong to the 50 selected games. Game metadata comes from [FronkonGames Steam Games Dataset](https://huggingface.co/datasets/FronkonGames/steam-games-dataset), and announcement dates come from Steam ISteamNews. The project detects complaints about performance, bugs, balance, content, and price, compares alert rates on announcement dates with eligible ordinary dates, and includes validation checks, a historical Kafka and Spark replay, and a dashboard for exploring events.

## Check the reported results

From the project root, run these offline checks with Python 3.11 or newer. They use only the standard library.

```sh
python -I reproduce_results.py
python -IB validation/verify.py
python -IB validation/complaints.py
python -IB validation/balance/check.py
```

The [main verifier](reproduce_results.py) checks the archived tables and recomputes the reported counts and scores. The [external checks](validation/README.md) verify the dashboard model files and use saved predictions. The [balance check](validation/balance/README.md) changes only the keyword labels. Run full rebuilds in a separate copy because they overwrite archived files.

The video was recorded on Dec 11 and shows the archived figures. The final report uses the matched-date analysis in validation/dates.

- **Archived alerts.** Alerts fired on 786 of 5,878 announcement dates (13.37%) and 222 of 2,500 sampled ordinary dates (8.88%). Giving each of the 50 games equal weight yields a **+1.86 percentage-point** gap (95% interval **−0.40 to +4.13**). [Event sensitivity and PUBG weekday checks](outputs/report_sensitivity.json)
- **[Matched dates](validation/dates/README.md#matching-by-game-month-and-review-volume).** With the same eligibility rules for both groups, the average gap per game was **+2.66 points** at 30 reviews per week and **+2.14** at 50. At 30, only **589 of 5,337** eligible announcement dates matched an ordinary date in the same game and calendar month with similar prior-week volume. The gap was **+1.24 points** (95% interval **−5.12 to +6.77**). The interval includes zero.
- **Five-topic detection.** Both comparison models trained on the same 12,000 reviews. On 3,000 held-out reviews, macro-F1 against keyword labels was **0.667 TF-IDF** and **0.776 DistilBERT**. Excluding “co-op” and “co op” from the balance rule removed 31 of 68 positive labels without changing [predictions](outputs/test_predictions.csv.gz).
- **Human Price mentions.** On 200 published reviews, F1 was **0.637** for the rule, **0.545** for TF-IDF and **0.488** for DistilBERT. On the 170 reviews from games outside training, the rule flagged **35** and found **25** human-marked mentions. TF-IDF flagged **70** and found **33**. The rule’s F1 lead was **+0.060**, with a 95% game-level interval of **−0.057 to +0.176**. One reader supplied these Price labels. The team’s five-topic human panel awaits independent ratings. [Human scores, public data and method](outputs/MODEL_AND_REPLAY.md#external-human-check-for-price)
- **[Dashboard model](validation/README.md#price-mentions-in-full-reviews).** A separate TF-IDF model trained on 1,509,088 reviews found 32 of 47 SRec Price mentions (F1 **0.660**). Mentions include praise. In the [SteamGauge pilot](validation/README.md#five-topic-complaint-pilot), it found **6 of 12** known complaint–topic pairs with complete text. Requiring a downvote kept **4**. The dashboard chart kept **5** across three reviews. One more pair lacked complete text. Each dataset had one annotator.
- **Historical replay.** On the same 4,083 reviews, raising the batch cap from 250 to 1,000 cut median first-send-to-last-save time from **3.631 to 1.643 seconds** across three runs per setting. Use the included 2,218-vote PUBG sample to exercise the actual Kafka and Spark pipeline. [Run the pilot](outputs/SCALE_REPLAY.md#run-the-packaged-pilot) · [Nine measured runs](outputs/scale_replay.csv)

To repeat the [date comparisons](validation/dates/README.md) offline, use Python 3.11 with NumPy, pandas and SciPy installed. The last command writes a separate copy of the sensitivity results.

```sh
python -B validation/dates/compare.py
python -B validation/dates/match.py
python -B report_sensitivity.py --output sensitivity-check.json
```

## Try the two PUBG cases

[Download the classroom dashboard](examples/pubg-workshop.zip) or unzip the copy in this repository. It contains 31 observed days, both announcements, their original counts and 12 source excerpts. Use Python 3.11. From inside the extracted `Live-demo` folder:

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

In Windows Command Prompt, activate with `.venv\Scripts\activate.bat`. Once the four display dependencies are installed, both pages run offline.

For the **73-second classroom demo**, start on the November 25 PUBG promotion. In **Update events**, select **2020-12-11**. Hover over the **performance** bars under **Selected event**. Performance complaints fell from **6.01% to 3.58%** of all reviews, averaging each day's share equally. [Before and after rates](outputs/pubg_two_events.json)

Scroll to **Why**. Of **238** complaints in the following week, the largest displayed group had **88** reviews about performance and matchmaking. Its size tells you what players discussed that week. The bars show how the share changed across weeks. In the **50**-review value-for-money group, find **82530126**. Choose **price** under **Source reviews** to see the December 17 excerpt about being unable to play. [December themes and review IDs](outputs/summaries/578080_2020-12-11.json)

## Reproduce the source data

Use Python 3.12, JDK 17, and enough disk space for the 8 GB source CSV, its shards, Spark working files, and Parquet outputs. Set `JAVA_HOME` to JDK 17. **Run `download.py` to fetch the fixed reviews dataset from Kaggle**; the script does not substitute another dataset. Set up Kaggle CLI credentials if your environment requires them.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python download.py reviews
python download.py meta
python prepare_csv.py data/raw/steam-reviews-2021/steam_reviews.csv data/raw/steam-reviews-2021/shards
spark-submit --master 'local[*]' --driver-memory 8g explore.py --input data/raw/steam-reviews-2021/shards
spark-submit --master 'local[*]' --driver-memory 8g clean.py
END_DATE=$(awk '/最晚评论时间/ {print $3}' outputs/stats.md)
python fetch_news.py --appids-file outputs/top50_appids.txt --end-date "$END_DATE"
spark-submit --master 'local[*]' --driver-memory 8g timeline.py
```

`data/` is ignored by Git. The committed `outputs/` files document the measured run; re-running the scripts regenerates the data locally. The baseline labels and event comparisons are research prototypes and should not be read as ground truth or causal effects.

## 1. Announcement coverage and daily tables

After the source-data commands, build the first-party announcement audit, merged event days, and daily review counts:

```bash
spark-submit --master 'local[*]' --driver-memory 8g audit_news.py
spark-submit --master 'local[*]' --driver-memory 8g build_events.py
spark-submit --master 'local[*]' --driver-memory 8g daily_agg.py
```

The measured run produced 50 rows in `outputs/news_coverage.csv`, 5,878 events in `data/parquet/events/`, and 1,403 PUBG days in `data/parquet/daily/`. `timeline.py` and these scripts use the same Steam feed filter.

## 2. Weak labels and topic scores

```bash
spark-submit --master 'local[*]' --driver-memory 8g weak_label.py
python train_baseline.py
python score_all.py
spark-submit --master 'local[*]' --driver-memory 8g daily_topics.py
```

The five rules label performance, bugs, balance, content, and price complaints. `train_baseline.py` draws about two million reviews, splits by game, and fits TF-IDF logistic regressions. The trained models are in `models/baseline/`; the full score and daily topic tables are regenerated under ignored `data/parquet/` paths. **The reported F1 scores measure agreement with keyword-generated weak labels, not accuracy against human labels.**

## 3. Event impact and placebo dates

```bash
python event_impact.py
```

The [alert rule](event_impact.py#L17-L49) compares daily complaint shares in the seven days before and after a date, excluding the date itself. Each week needs at least 30 reviews. An alert requires a change of at least five percentage points in either direction and a Welch test with p below 0.05 on the same measure. Of 5,878 archived announcements, 483 fell below the minimum and 11 more lacked a usable test. Other announcements can overlap these windows, so the results cannot establish cause. [PUBG timeline](outputs/sample_timeline.png)

The [archived ordinary dates](outputs/false_alert_rate.csv) survive only as totals per game. A [fresh run](event_impact.py#L95-L117) sorts candidates before sampling up to 50 per game and saves each draw in `outputs/control_dates.csv`. It cannot recover the original dates. The [separate comparison](validation/dates/README.md#what-qualifies) uses every eligible ordinary date before matching.

Around November 25, the PUBG recommendation share rose **14.76 percentage points** and the overall complaint rate fell **14.29 points**. Around December 11, recommendations fell **8.51 points** and complaints rose **5.53 points**. Recommendation shares pool votes across each week. Complaint rates average the daily shares. Every downvote counts as a complaint. A recommending review also counts when it contains both a topic keyword and a negative keyword. The direction must be measured for each window. [Both PUBG comparisons](outputs/pubg_two_events.json)

## 4. Cached complaint explanations

Set `OPENAI_API_KEY` in your shell, then run `python run_summaries.py`. This writes summaries for two PUBG events and the first ten flagged events. To generate one event, run `python summarize_event.py --appid 578080 --event-date 2020-11-25 --provider openai`. Existing JSON files are reused without API calls. Before writing, the script checks that each cited excerpt occurs verbatim in its source review. **Never commit an API key or Kaggle credential.**

## 5. Offline dashboard

```bash
python prepare_dashboard_meta.py
./run_dashboard.sh
```

Open `http://localhost:8501` after the server starts. The dashboard reads the locally generated Parquet tables, the committed CSV and JSON results, and cached summaries. It does not run Spark or call the OpenAI API while serving a page. A missing summary shows “Summary not generated”; a missing similarity result shows a placeholder. `data/` remains local and is never committed.

## 6. Similar games graph

With the cleaned review Parquet and game metadata available locally, run GraphFrames using the Spark 4 / Scala 2.13 package:

```bash
spark-submit --master 'local[*]' --driver-memory 8g \
  --packages io.graphframes:graphframes-spark4_2.13:0.12.3 build_graph.py
```

This builds game, tag, and multi-game reviewer vertices. The game similarity score is the mean of tag Jaccard and reviewer Jaccard. `outputs/similar_games.csv` contains five neighbors per top-50 game; `outputs/graph_stats.md` records the graph size. The optional community detection step was not run. The 8g driver setting is half of the 16 GB memory on the measured machine; adjust it to half of your machine's memory when reproducing elsewhere.

`outputs/RUN_REPORT.md` lists each task's acceptance result and artifact paths. The repository includes result tables, figures, cached summaries, fitted baseline models and the small PUBG examples. The full review archive and full-scale Parquet tables are rebuilt under the ignored `data/` directory.

## 7. Model comparison and historical replay

[Zeming Liang’s results and reproduction guide](outputs/MODEL_AND_REPLAY.md) covers the GPU experiment, the 300-review blind test and three Kafka replay runs. On 3,000 held-out reviews, macro-F1 against keyword labels was **0.667 for TF-IDF** and **0.776 for DistilBERT** with matched training data. The separate five-topic human panel is pending. The external price test is reported above. The original full-data baseline and batch dashboard are unchanged.

To see the PUBG replay without downloading the archive or running Kafka, start `python -m streamlit run app.py --server.address 127.0.0.1` and choose **Historical replay** in the sidebar. The saved run reproduces both announcement windows. New verified runs appear automatically. [Dashboard preview](outputs/replay_dashboard.png)

```mermaid
flowchart TD
    A["sample_reviews.py · Steam Reviews 2021"] --> B["explore.py and clean.py · separate model and PUBG tables"]
    B --> C["weak_label.py → model_comparison.py"]
    C --> D["Paired test on held-out games"]
    D --> T["validation/balance/check.py · revised co-op labels with fixed predictions"]
    C --> E["Blind panel → human scoring after labeling"]
    C --> K["Frozen price predictions → external SRec human labels"]
    D --> L["reproduce_results.py · offline numerical checks"]
    K --> L
    M["Announcement, placebo and nine-run replay tables"] --> L
    M --> N["report_sensitivity.py · date margins and review minimums"]
    O["Dashboard TF-IDF model"] --> R["validation/verify.py · SRec and SteamGauge checks"]
    R --> S["validation/complaints.py · compare model, downvote and chart filters"]
    O --> P["Daily complaint counts"]
    P --> Q["event_impact.py · alerts and new sampled ordinary dates"]
    P --> U["validation/dates/compare.py · apply the same rules to both groups"]
    M --> U
    U --> V["validation/dates/match.py · match by game, month and prior volume"]
    B --> F["replay.py · local Kafka → Spark"]
    F --> G["Verify review records and daily totals"]
    G --> H["pages/Historical_replay.py"]
    I["Saved PUBG run if no verified local run exists"] --> H
    H --> J["tests/observe_replay.py · optional browser timing"]
```
