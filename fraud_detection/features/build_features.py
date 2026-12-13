from __future__ import annotations

import json
import logging

import joblib

from fraud_detection.config import load_config, resolve_path, set_seed
from fraud_detection.features.engineering import build_causal_splits_and_save

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cfg = load_config()
    set_seed(cfg["seed"])

    pdir = resolve_path(cfg["data"]["processed_dir"])
    fcfg = cfg["features"]
    prep, meta = build_causal_splits_and_save(
        processed_dir=pdir,
        drop_high_missing_thresh=fcfg["drop_high_missing_thresh"],
        max_categories=fcfg["max_categories"],
    )

    artifacts_dir = resolve_path(cfg["outputs"]["artifacts_dir"])
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(prep, artifacts_dir / "preprocessor.joblib")

    with open(pdir / "feature_metadata.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print(json.dumps(meta, indent=2))
