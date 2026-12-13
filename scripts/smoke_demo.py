"""Test the real local server, static workbench and persisted API review flow."""
from __future__ import annotations
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

import httpx

def main():
    with TemporaryDirectory(prefix="fraud-smoke-") as folder:
        log=Path(folder)/"server.log"
        with log.open("w",encoding="utf-8") as f:
            # Ask the actual server to exit, even behind the Windows venv launcher.
            entry = "import sys; from fraud_detection.demo.run import main; main(stop_stream=sys.stdin)"
            process=subprocess.Popen([sys.executable,"-c",entry,"--no-browser"],stdin=subprocess.PIPE,
                  stdout=f,stderr=subprocess.STDOUT,env={**os.environ,"PYTHONUNBUFFERED":"1"})
        try:
            url=None
            for _ in range(120):
                output=log.read_text(encoding="utf-8",errors="replace")
                match=re.search(r"FRAUD_DEMO_URL=(http://127\.0\.0\.1:\d+)",output)
                if match and "Application startup complete." in output:
                    url=match[1];break
                if process.poll() is not None:raise RuntimeError(output)
                time.sleep(.25)
            if url is None:raise RuntimeError(log.read_text())
            with httpx.Client(base_url=url,trust_env=False,timeout=15) as c:
                assert "From transaction" in c.get("/").text
                assert c.get("/ui.js").status_code==200
                assert c.get("/ready").json()["status"]=="ready"
                cases={}
                for name in ("routine","review"):
                    s=c.get("/demo/scenarios").json()
                    payload={**s["cases"][name],"transaction_id":s["next_id"],"transaction_dt":s["next_time"]}
                    response=c.post("/score",json=payload);response.raise_for_status()
                    cases[name]=response.json()
                    assert c.post("/score",json=payload).status_code==409
                    assert len(cases[name]["reasons"])==3
                assert not cases["routine"]["is_flagged"] and cases["review"]["is_flagged"],cases
                alert=cases["review"]["prediction_id"]
                assert c.get("/alerts").json()["count"]==1
                result=c.patch(f"/alerts/{alert}",json={"status":"confirmed_fraud","reviewer":"smoke-test"})
                assert result.status_code==200
                assert c.get("/alerts?status=confirmed_fraud").json()["count"]==1
                assert c.get("/demo/benchmark").json()["dataset"]["test_rows"]==118108
                print("Verified live browser assets, readiness, routine/flagged scores, TreeSHAP, duplicate protection, saved review and aggregate evidence.")
        finally:
            if process.poll() is None:
                process.stdin.close()
                try:
                    process.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    process.kill();process.wait()
                    raise
        if process.returncode:
            raise RuntimeError(log.read_text(encoding="utf-8",errors="replace"))

if __name__=="__main__":main()
