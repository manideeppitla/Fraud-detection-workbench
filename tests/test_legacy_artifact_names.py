from pathlib import Path
import sys
import joblib
from fraud_detection.features.engineering import FraudPreprocessor
from fraud_detection.models.artifacts import legacy_artifact_imports, load_trusted_artifact

def test_load_pre_rename_artifact(tmp_path,monkeypatch):
    path=tmp_path/"legacy.joblib"
    with legacy_artifact_imports(), monkeypatch.context() as m:
        m.setattr(FraudPreprocessor,"__module__","src.features.engineering")
        joblib.dump(FraudPreprocessor(max_categories=23),path)
    prior=sys.modules.get("src.features.engineering")
    found=load_trusted_artifact(path)
    assert isinstance(found,FraudPreprocessor) and found.max_categories==23
    assert sys.modules.get("src.features.engineering") is prior
