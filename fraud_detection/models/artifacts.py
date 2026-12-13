"""Backward compatibility for trusted, locally generated preprocessor artifacts."""
from contextlib import contextmanager
import sys
from threading import RLock
from types import ModuleType

import joblib

from fraud_detection.features import engineering

_lock=RLock()

@contextmanager
def legacy_artifact_imports():
    # Trusted artifacts from before the rename refer to this module path.
    # Restore the original module table after loading.
    with _lock:
        root, features=ModuleType("src"),ModuleType("src.features")
        root.__path__=[];features.__path__=[]
        root.features=features;features.engineering=engineering
        registered={"src":root,"src.features":features,"src.features.engineering":engineering}
        absent=object()
        prior={k:sys.modules.get(k,absent) for k in registered}
        try:
            sys.modules.update(registered)
            yield
        finally:
            for k,v in prior.items():
                if v is absent:sys.modules.pop(k,None)
                else:sys.modules[k]=v

def load_trusted_artifact(path):
    with legacy_artifact_imports():
        return joblib.load(path)
