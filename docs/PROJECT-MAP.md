# Source map

| Path | Responsibility |
| --- | --- |
| `fraud_detection/data/` | Load and time-split the original dataset |
| `fraud_detection/features/` | Build history features and fit preprocessing |
| `fraud_detection/models/train.py` | Train and compare the original models |
| `fraud_detection/evaluation/metrics.py` | Calculate ranked alerts, threshold costs, and month-by-month performance |
| `fraud_detection/api/routes.py` | Define API inputs and the review workflow |
| `fraud_detection/api/predictor.py` | Apply preprocessing, model scoring, and TreeSHAP |
| `fraud_detection/demo/run.py` | Start the project-local synthetic workbench |
| `web_demo/` | Asset source for the browser-only site; synthetic model only |
| `results/` | Aggregate evidence and independent replay report |
| `tests/` | Tests for scoring, time splits, validation, and review persistence |

This edition renamed the previous `src` namespace to `fraud_detection`. The original laptop version was not overwritten. A compatibility loader handles trusted local preprocessing artifacts saved before the namespace rename. It is tested against an old-style artifact; production pickles from unknown sources are unsafe.
