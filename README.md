# Fraud Detection Analyst Workbench

**Manideep Pitla · ML engineering portfolio project**

A chronological fraud-detection experiment and a live analyst workflow: score a transaction with XGBoost, see its strongest local explanations, then save a review decision. The hosted demo scores generated examples in the browser. The local Python edition trains a small model on synthetic data and serves a FastAPI app. It does **not** need the IEEE-CIS CSVs, a shared database, a Kaggle sign-in, or model downloads.

## Public demo

[Open the browser workbench](https://fraud-detection-workbench.gauzypartridge256.chatgpt.site). No setup or sign-in: public inputs are evaluated locally by the exported synthetic XGBoost trees, and review decisions stay in the current browser tab. The public version does not run the Python API or expose original transaction data. Amounts are entered and displayed in INR with a fixed demo conversion; the backend and model retain their original feature units. This is not live FX.

See the [project map](docs/PROJECT-MAP.md) for the training, evaluation and API code.

## Run the local Python demo

**Windows:** Extract the ZIP and double-click `start-workbench.cmd`. First setup needs Python 3.12 or uv and internet for dependencies. Leave the command window open.

**Linux/macOS:** From this directory with Python 3.12 available:

```bash
bash start-workbench.sh
```

Use the browser address printed by the launcher; it only works on the same computer. If you prefer manual setup, install `requirements-demo.txt` into an isolated Python 3.12 environment and run `python -m fraud_detection.demo.run`.

1. Click **Routine purchase** and **Score transaction**. This scenario should stay below the review threshold.
2. Click **Review example** and score it. Compare the score with the threshold and show which inputs pushed the raw model output up or down.
3. In the **Analyst queue**, mark the alert **Confirmed fraud** or **False alarm**, then refresh. The decision persists within this demo session.
4. Scroll to **What the model caught** for the original held-out evidence, or open **API documentation** to show the FastAPI contract.

The interactive examples deliberately use a small raw-feature XGBoost on generated transactions so they work with an empty history. The original trained model, described below, also used causal history features and an Isolation Forest score. The demo counts and scores are not the IEEE-CIS benchmark. Its SQLite database and generated artifacts are discarded at shutdown. Do not enter real customer data.

## Original chronological evaluation

The original training run used the [IEEE-CIS competition data](https://www.kaggle.com/competitions/ieee-fraud-detection/data): 590,540 rows split in time order into 354,324 training, 118,108 validation, and 118,108 test transactions. The test set contained 4,064 frauds (3.44%). Preprocessing was fitted on train only; historical features used strictly earlier timestamp rows. At the 1% test alert budget, 1,181 transactions could be reviewed.

| Model | Average precision (AP) | Precision @ 1% | Recall @ 1% | Fraud caught |
| --- | ---: | ---: | ---: | ---: |
| Random ranking | 0.0347 | 3.30% | 0.96% | 39 |
| Logistic regression | 0.1969 | 23.45% | 6.82% | 277 |
| Random forest | 0.4511 | 83.74% | 24.34% | 989 |
| XGBoost, raw-feature ablation | **0.4740** | **87.55%** | **25.44%** | **1,034** |
| XGBoost, engineered + anomaly | 0.4625 | 86.71% | 25.20% | 1,024 |

The enhanced model was kept based on validation, not on test. The simpler XGBoost generalised slightly better on this later test. That is evidence to recheck the engineered features on new time windows, not an invitation to pick a model retroactively on the test set. The original report calls AP “PR-AUC”; the implementation uses scikit-learn's [average precision](https://scikit-learn.org/1.5/modules/generated/sklearn.metrics.average_precision_score.html), not trapezoidal PR area.

**Different operating policies:** 86.71% precision applies to the **top 1% ranked** queue. The original validation-selected cost threshold instead flagged **12.73%** of test transactions and had **18.18% precision / 67.25% recall**. Its missed-fraud and false-alarm costs were hypothetical, not reported savings. Neither score is a calibrated probability, and TreeSHAP feature contributions are explanations of the model, not proof of what caused fraud.

I replayed the original saved model against all 118,108 test rows; its ranking metrics matched the original record exactly. See [verification and replay](results/verification.md). Only aggregate historical results are included in [results/ieee-summary.json](results/ieee-summary.json). Raw rows, precomputed alert examples, personal files, local databases, and original trained artifacts are **not** in the shareable copy.

## Engineering

```text
User form → FastAPI validation → train-fitted preprocessing → XGBoost
                                   prior history if available  │
                         analyst decision ← SQLite queue ← score + TreeSHAP
```

- API: `GET /health`, `GET /ready`, `POST /score`, `GET /alerts`, `PATCH /alerts/{id}`.
- Formula: `missed_fraud_cost × FN + false_alarm_cost × FP`. New training searches every distinct validation score, handles tied scores together, and considers the policy of flagging nothing. Historical results were preserved and not silently recalculated with this new selection method.
- Validation guards: finite, bounded amounts and IDs; optional raw fields cannot overwrite canonical inputs, labels or engineered features; duplicate IDs return a conflict; readiness checks model and database.
- Known gaps: cold-start history has fewer inputs than offline scoring, arrival order may differ from event time, and real payment fraud needs delayed labels, calibration, monitoring, auth and a production threat model. This local workbench is not designed to be exposed publicly.

## Verify or reproduce

To check the browser model against 72 Python reference predictions, run `node verify-model.mjs` from `web_demo/` using Node.js 22 or newer. For the Python checks, run the following from the repository root.

```text
python -m pytest -q
python -m scripts.smoke_demo
```

Run from the project folder using the environment the launcher created. The original-artifact-only test skips if the excluded original model is absent. See [results/verification.md](results/verification.md) for what was run.

To reproduce the full experiment, independently accept the [Kaggle competition terms](https://www.kaggle.com/c/ieee-fraud-detection/rules), put `train_transaction.csv` and `train_identity.csv` in `data/raw/`, install the full `requirements.txt`, then:

```text
python -m fraud_detection.data.split
python -m fraud_detection.features.build_features
python -m fraud_detection.models.train
```

Training is resource intensive. For original artifacts you trust, `python -m scripts.replay_original --project PATH_TO_ORIGINAL` re-scores the prepared holdout in chunks without re-training or writing files. Never load untrusted Joblib/Pickle artifacts. The optional Compose configuration binds the **synthetic** demo to local port 8000; the normal Windows/Linux launcher doesn't require Docker.
