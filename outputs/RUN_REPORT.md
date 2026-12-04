# Steam 更新影响分析运行报告

运行日期：2026-12-03。本机运行；Spark `local[*]`，driver memory 8g（本机内存 16 GB）。数据集固定为 `najzeko/steam-reviews-2021`。

## 数据复现：通过

顺序运行 `download.py reviews`、`download.py meta`、`prepare_csv.py`、`explore.py`、`clean.py`、`fetch_news.py`。公开 Kaggle 下载成功；本机没有 `~/.kaggle/kaggle.json`，未使用凭据。原始 CSV 8,171,787,229 字节，55 个 CSV 分片，原始评论 **21,747,371** 行；清洗后 **7,713,853** 行。前 50 个游戏的公告 JSON 均已生成。

产物：`data/raw/steam-reviews-2021/`、`data/raw/source.json`、`data/meta/games.csv`、`data/parquet/reviews/`、`data/parquet/reviews_clean/`、`data/news/*.json`、`outputs/count.txt`、`outputs/stats.md`、`outputs/top50_appids.txt`。

## 任务 1：通过

验收：`outputs/news_coverage.csv` **50 行数据**；Spark 读取 `data/parquet/events/` 得 **5,878** 个事件；`data/parquet/daily/` 中 appid 578080 有 **1,403** 行。

脚本：`audit_news.py`、`build_events.py`、`daily_agg.py`。产物：`outputs/news_coverage.csv`、`outputs/news_coverage.md`、`data/parquet/events/`、`data/parquet/daily/`。README 已补运行说明。

## 任务 2：通过

验收：`outputs/baseline_metrics.md` 含五个主题的 F1（performance 0.954、bugs 0.953、balance 0.926、content 0.983、price 0.972）；`data/parquet/topic_scores/` 与 `reviews_clean/` 同为 **7,713,853** 行；`data/parquet/daily_topics/` 中 PUBG 有 **1,403** 天，五个主题率列均非空。按游戏互斥划分训练/测试，实际抽样 1,999,558 条。F1 衡量与弱标签的一致程度。

脚本：`weak_label.py`、`train_baseline.py`、`score_all.py`、`daily_topics.py`。产物：`data/parquet/weak_labels/`、`outputs/weak_label_stats.md`、`models/baseline/`、`outputs/baseline_metrics.md`、`outputs/baseline_metrics.json`、`data/parquet/topic_scores/`、`data/parquet/daily_topics/`。

## 任务 3：通过（更正后的验收口径）

验收：`data/parquet/event_impact/` 与 `outputs/event_impact.csv` 均为 **5,878** 行；`outputs/false_alert_rate.csv` 有 **50** 行，平均每游戏误报率 **8.88%**。`outputs/pubg_two_events.json` 同时保留推荐率与投诉率差值：

| PUBG 事件日 | 推荐率 after − before | 投诉率 after − before | 前/后评论数 |
| --- | ---: | ---: | ---: |
| 2020-11-25 | +14.76pp | −14.29pp | 360 / 761 |
| 2020-12-11 | −8.51pp | +5.53pp | 385 / 496 |

用户确认 pilot 的 +14.7/−8.5pp 是推荐率差值；投诉率差值符号相反属于预期行为。保持现有投诉率定义不变，并在 `outputs/event_impact.md` 补充说明。脚本：`event_impact.py`。产物：`data/parquet/event_impact/`、`outputs/event_impact.csv`、`outputs/false_alert_rate.csv`、`outputs/event_impact.md`、`outputs/pubg_two_events.json`。

## 任务 4：通过

通过 OpenAI API 生成并缓存 **12** 个事件摘要：两个 PUBG 事件，加上 `event_impact.csv` 中 flagged 前 10 个事件。`summarize_event.py` 对 after 7 天投诉评论按 helpful 票排序、最多取 400 条；TF-IDF + KMeans 选 k=3..6，再用 LLM 写簇原因并排序。运行前当前 shell 不含 `OPENAI_API_KEY`，因此使用用户此前提供的密钥，只在任务 4 的进程环境中传入，未写入代码或产物。

验收：`outputs/summaries/578080_2020-11-25.json` 与 `outputs/summaries/578080_2020-12-11.json` 各有 3 个主题；每主题 2 条带 review_id 的引用，脚本与独立复核均确认摘录逐字出现在源评论中。已缓存事件再次运行时不请求 API。脚本：`summarize_event.py`、`run_summaries.py`。产物：`outputs/summaries/*.json`、`outputs/run_summaries.log`。

## 任务 5：通过

Streamlit 单页仪表盘只读本地 CSV、Parquet 与摘要 JSON，不现场运行 Spark 或调用 LLM。页面含游戏和日期选择、推荐率与评论量时间线、事件表、五主题前后图、Why 原因与引用、源评论表、相似游戏卡片和数据版本信息。缺少摘要时显示 “Summary not generated”，缺少相似游戏时显示占位内容。已在浏览器实测 PUBG 2020-11-25 事件完整显示；切换到 Counter-Strike: Source (240) 无报错。图表配色和坐标轴文字经截图复核。PUBG 冷数据读取基准 **0.323 秒**；已缓存的 Streamlit 服务端页面渲染日志为 **0.060 秒**，浏览器端首屏耗时未做独立精确计时。

脚本：`app.py`、`data_access.py`、`prepare_dashboard_meta.py`、`run_dashboard.sh`、`.streamlit/config.toml`。产物：`outputs/top50_games.csv`，以及本次对话中展示的仪表盘现场截图。运行：`./run_dashboard.sh`，访问 `http://localhost:8501`。README 已补 Dashboard 说明。

## 任务 6：通过

使用与本机 Spark 4.0 / Scala 2.13 匹配的 GraphFrames 0.12.3，构建 top50 游戏、标签及至少评论过两款 top50 游戏的作者顶点，并建立 game–tag / game–author 边。GraphFrames 实测 **849,694** 个顶点、**2,402,393** 条边。相似度为标签 Jaccard 和作者 Jaccard 各占 0.5；未运行可选 LPA。

验收：`outputs/similar_games.csv` 有 **250** 行，每款游戏 5 行；PUBG 相似列表包含射击游戏《Tom Clancy's Rainbow Six Siege X》，以及《Rust》。脚本：`build_graph.py`。产物：`outputs/similar_games.csv`、`outputs/graph_stats.md`、`outputs/build_graph.log`。README 与 `requirements.txt` 已更新匹配的安装与运行命令。

## 备注

基线 F1 只表示模型与弱监督关键词标签的一致性，不能作为人工标注的真实准确率。公告与评论的前后差异是观察性结果，不单独证明更新造成了变化。
