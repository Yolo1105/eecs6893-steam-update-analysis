# EECS 6893 · Steam Update Impact Analysis

This project analyzes Steam reviews around official game announcements. The fixed review source is Kaggle's [Steam Reviews 2021](https://www.kaggle.com/datasets/najzeko/steam-reviews-2021) (`najzeko/steam-reviews-2021`). The full run contains 21,747,371 raw reviews and 7,713,853 cleaned English reviews. Game metadata comes from [FronkonGames Steam Games Dataset](https://huggingface.co/datasets/FronkonGames/steam-games-dataset); announcement dates come from Steam ISteamNews.

## Check the reported results

From the extracted project, run this offline with Python 3.11 or newer. It needs only Python's standard library.

```sh
python -I reproduce_results.py
```

The command reads the bundled tables, checks their SHA-256 hashes and recomputes the results. A missing or changed input produces a failure with its filename. [Verifier](reproduce_results.py)

- **Announcement alerts.** 786 of 5,878 announcement dates (13.37%) and 222 of 2,500 placebo dates (8.88%) triggered an alert. Giving each of the 50 games equal weight yields a smaller **+1.86 percentage-point** gap. The separate `python report_sensitivity.py` analysis uses NumPy and pandas to reproduce its 95% interval of **−0.40 to +4.13** and the two PUBG weekday checks. [Event sensitivity analysis](outputs/report_sensitivity.json)
- **Five-topic detection.** On 3,000 held-out reviews, macro-F1 against keyword labels was **0.667 TF-IDF** and **0.776 DistilBERT**. [Frozen decisions and targets](outputs/test_predictions.csv.gz)
- **Human Price mentions.** On 200 published reviews, F1 was **0.637** for the rule, **0.545** for TF-IDF and **0.488** for DistilBERT. On the 170 reviews from games outside training, the rule flagged **35** and found **25** human-marked mentions. TF-IDF flagged **70** and found **33**. The rule’s F1 lead was **+0.060**, with a 95% game-level interval of **−0.057 to +0.176**. One reader supplied these Price labels. The team’s five-topic human panel awaits independent ratings. [Human scores, public data and method](outputs/MODEL_AND_REPLAY.md#external-human-check-for-price)
- **Historical replay.** On the same 4,083 reviews, raising the batch cap from 250 to 1,000 cut median first-send-to-last-save time from **3.631 to 1.643 seconds** across three runs per setting. Use the included 2,218-vote PUBG sample to exercise the actual Kafka and Spark pipeline. [Run the pilot](outputs/SCALE_REPLAY.md#run-the-packaged-pilot) · [Nine measured runs](outputs/scale_replay.csv)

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

The script compares the seven days before and after each Steam announcement, excluding the event day. It applies Welch tests to daily complaint rates and estimates false alerts on days without nearby announcements. The measured run has 5,878 event rows and a mean per-game placebo alert rate of 8.88%. Other announcements can fall in the same window. [PUBG recommendation timeline and announcement dates](outputs/sample_timeline.png)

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
    C --> E["Blind panel → human scoring after labeling"]
    C --> K["Frozen price predictions → external SRec human labels"]
    D --> L["reproduce_results.py · offline numerical checks"]
    K --> L
    M["Announcement, placebo and nine-run replay tables"] --> L
    B --> F["replay.py · local Kafka → Spark"]
    F --> G["Verify review records and daily totals"]
    G --> H["pages/Historical_replay.py"]
    I["Saved PUBG run if no verified local run exists"] --> H
    H --> J["tests/observe_replay.py · optional browser timing"]
```
