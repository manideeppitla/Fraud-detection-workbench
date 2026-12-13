# Release verification

- **Original Windows checkout:** all 10 existing tests passed, including original trained-model live scoring. The source was not overwritten.
- **Original held-out replay on Windows:** re-scored all 118,108 prepared test transactions from the original saved preprocessor, XGBoost bundle, and Isolation Forest in batches. The recorded ranking results matched exactly: AP 0.462547; 1,024 frauds in the 1,181-alert queue; 86.7062% precision and 25.1969% recall. The separately reported cost-threshold confusion counts were also reproduced. See [verified-replay.json](verified-replay.json). This is inference replay, not a full retrain.
- **Shareable checkout, fresh CPU environment:** 14 tests passed, one skipped because the original artifacts are intentionally excluded. Smoke test ran a real loopback HTTP server and checked fresh session startup, both score cases, TreeSHAP reasons, duplicate handling, persisted analyst review, static workbench assets, and the aggregate benchmark response.
- **Launchers:** the Python entry point was tested on Linux. The Windows CMD wrapper and Docker image were not executed in this release check.

## Professional folder and browser edition

- After the package and file rename, 15 tests passed and one trusted-original-artifact test skipped (original model not distributed). The loopback demo smoke test passed again.
- A compatibility fixture proved that the renamed project can read a trusted artifact referencing its previous Python module path.
- The exported browser model matched Python XGBoost on 72 generated transactions; maximum observed score difference was about 0.00000006. On the live public site, the routine scenario stayed below threshold, the review example was flagged, and the review decision persisted after refresh in the same tab.
