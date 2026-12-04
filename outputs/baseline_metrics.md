# TF-IDF logistic regression baseline

- Sample: 1,999,558 / 7,713,853 reviews; game-disjoint split: 252 train / 63 test games.
- TF-IDF: 1–2 gram, max_features=200,000; fitted features=200,000.
- Labels are weak supervision rules, so these scores measure agreement with the rules, not human-verified accuracy.

| Topic | Precision | Recall | F1 |
| --- | ---: | ---: | ---: |
| performance | 0.915 | 0.996 | 0.954 |
| bugs | 0.913 | 0.997 | 0.953 |
| balance | 0.865 | 0.997 | 0.926 |
| content | 0.968 | 0.999 | 0.983 |
| price | 0.947 | 0.998 | 0.972 |

Macro-F1: **0.958**.
