import pytest
from fraud_detection.api.database import dispose_db

@pytest.fixture(autouse=True)
def isolated_db(tmp_path,monkeypatch):
    monkeypatch.setenv("DATABASE_URL","sqlite:///"+(tmp_path/"sandbox.db").as_posix())
    yield
    dispose_db()
