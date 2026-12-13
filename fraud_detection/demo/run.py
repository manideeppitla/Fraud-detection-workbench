"""Local synthetic demonstration; no Kaggle data, accounts, or model download."""
from __future__ import annotations

import argparse
from contextlib import asynccontextmanager
import json
import os
from pathlib import Path
import socket
from tempfile import TemporaryDirectory
from threading import Thread
import time
import webbrowser

import uvicorn
from fastapi import APIRouter, Depends
from fastapi.responses import FileResponse, JSONResponse
from sqlalchemy import func
from sqlalchemy.orm import Session

from fraud_detection.api.database import TransactionRecord, get_db
from fraud_detection.api.routes import app, set_scorer_for_testing
from fraud_detection.api.predictor import FraudScorer
from fraud_detection.config import resolve_path
from fraud_detection.demo.synthetic_data import CASE_INPUTS, train_demo

router=APIRouter(include_in_schema=False)
ASSETS=Path(__file__).with_name("web")
DEMO_HEADERS={"Cache-Control":"no-store","X-Content-Type-Options":"nosniff",
  "Content-Security-Policy":"default-src 'none'; style-src 'self'; script-src 'self'; connect-src 'self'; img-src 'self'; base-uri 'none'; frame-ancestors 'none'; form-action 'self'"}

@router.get("/")
def dashboard():
    return FileResponse(ASSETS/"index.html",headers=DEMO_HEADERS)

@router.get("/ui.css")
def styles():
    return FileResponse(ASSETS/"ui.css",media_type="text/css",headers=DEMO_HEADERS)

@router.get("/ui.js")
def javascript():
    return FileResponse(ASSETS/"ui.js",media_type="text/javascript",headers=DEMO_HEADERS)

@router.get("/demo/scenarios")
def scenarios(db:Session=Depends(get_db)):
    last_id,last_time=db.query(func.max(TransactionRecord.transaction_id),
                               func.max(TransactionRecord.transaction_dt)).one()
    return JSONResponse({"cases":CASE_INPUTS,"next_id":max(900000,last_id or 0)+1,
                         "next_time":max(600000,last_time or 0)+120},headers=DEMO_HEADERS)

@router.get("/demo/benchmark")
def benchmark():
    with resolve_path("results/ieee-summary.json").open(encoding="utf-8") as f:
        return JSONResponse(json.load(f),headers=DEMO_HEADERS)

app.include_router(router)

def main(*, stop_stream=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port",type=int,default=0,help="Loopback port; 0 chooses a free port.")
    parser.add_argument("--no-browser",action="store_true")
    parser.add_argument("--container",action="store_true",help="Container only: publish its port to a loopback host mapping.")
    args=parser.parse_args()
    if not 0<=args.port<=65535:parser.error("Port must be within 0–65535.")
    with TemporaryDirectory(prefix="fraud-workbench-") as runtime, socket.socket() as sock:
        folder=Path(runtime)
        # External DATABASE_URL / artifact settings must never redirect this demo.
        os.environ["DATABASE_URL"]="sqlite:///"+(folder/"demo.db").as_posix()
        model_dir=train_demo(folder/"artifacts")
        set_scorer_for_testing(FraudScorer(model_dir))
        sock.bind(("0.0.0.0" if args.container else "127.0.0.1",args.port))
        port=sock.getsockname()[1]
        address=f"http://127.0.0.1:{port}"
        server=uvicorn.Server(uvicorn.Config(app,host="127.0.0.1",port=port,access_log=False))
        if stop_stream is not None:
            def stop_on_eof():
                stop_stream.read()
                server.should_exit = True
            Thread(target=stop_on_eof, daemon=True).start()
        if not args.no_browser and not args.container:
            def open_when_ready():
                for _ in range(80):
                    if server.started:
                        webbrowser.open(address);return
                    time.sleep(.15)
            Thread(target=open_when_ready,daemon=True).start()
        print(f"FRAUD_DEMO_URL={address}",flush=True)
        print("Synthetic demo. Press Ctrl+C to stop; the session database is temporary.",flush=True)
        try:
            server.run(sockets=[sock])
        finally:
            set_scorer_for_testing(None)
            from fraud_detection.api.database import dispose_db
            dispose_db()

if __name__=="__main__":main()
