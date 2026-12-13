from __future__ import annotations

from contextlib import asynccontextmanager
from datetime import datetime, timezone
import logging
from threading import Lock
from typing import Literal
from typing import Optional

from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from sqlalchemy import desc, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from fraud_detection.api.database import (
    PredictionRecord,
    ReviewRecord,
    TransactionRecord,
    get_db,
    init_db,
)
from fraud_detection.api.schemas import (
    AlertItem,
    AlertsResponse,
    ReasonItem,
    ReviewUpdateRequest,
    ReviewUpdateResponse,
    ScoreRequest,
    ScoreResponse,
)
from fraud_detection.api.predictor import FraudScorer

_scorer: Optional[FraudScorer] = None
_model_lock = Lock()
log = logging.getLogger(__name__)


def get_scorer() -> FraudScorer:
    global _scorer
    with _model_lock:
        if _scorer is None:
            try:
                _scorer = FraudScorer()
            except Exception:
                log.exception("Unable to load trusted model artifacts")
                raise HTTPException(503, "Model not ready. Use the synthetic demo launcher or train local artifacts.")
        return _scorer


def set_scorer_for_testing(scorer: Optional[FraudScorer]) -> None:
    global _scorer
    _scorer = scorer


@asynccontextmanager
async def lifespan(_: FastAPI):
    init_db()
    yield


app = FastAPI(
    title="Intelligent Financial Fraud Detection API",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.exception_handler(RequestValidationError)
async def sanitized_validation_error(_: Request, exc: RequestValidationError) -> JSONResponse:
    # Do not echo arbitrary submitted data or non-finite JSON tokens.
    safe = [{k: item[k] for k in ("loc", "msg", "type")} for item in exc.errors()]
    return JSONResponse(status_code=422, content={"detail": safe})


@app.get("/ready")
def readiness(db: Session = Depends(get_db), scorer: FraudScorer = Depends(get_scorer)) -> dict[str, str]:
    try:
        db.execute(text("SELECT 1"))
    except Exception:
        log.exception("Readiness database check failed")
        raise HTTPException(503, "Database not ready.")
    return {"status": "ready", "model_version": scorer.model_version}


@app.post("/score", response_model=ScoreResponse, status_code=201)
def score_transaction(
    payload: ScoreRequest,
    db: Session = Depends(get_db),
    scorer: FraudScorer = Depends(get_scorer),
) -> ScoreResponse:
    existing_tx = (
        db.query(TransactionRecord)
        .filter(TransactionRecord.transaction_id == payload.transaction_id)
        .first()
    )
    if existing_tx is not None:
        raise HTTPException(
            status_code=409,
            detail=f"TransactionID {payload.transaction_id} already exists",
        )

    result = scorer.score_request(payload, db)

    tx_rec = TransactionRecord(
        transaction_id=payload.transaction_id,
        transaction_dt=payload.transaction_dt,
        transaction_amt=payload.transaction_amt,
        product_cd=payload.product_cd,
        card1=payload.card1,
        card2=payload.card2,
        addr1=payload.addr1,
        p_emaildomain=payload.p_emaildomain,
        r_emaildomain=payload.r_emaildomain,
        raw_features=payload.extra_features,
    )
    db.add(tx_rec)
    try:
        db.flush()
    except IntegrityError:
        db.rollback()
        if db.query(TransactionRecord).filter_by(transaction_id=payload.transaction_id).first() is not None:
            raise HTTPException(409, "This transaction ID has already been scored.")
        raise

    pred_rec = PredictionRecord(
        transaction_pk=tx_rec.id,
        transaction_id=payload.transaction_id,
        score=result["score"],
        threshold_used=result["threshold_used"],
        is_flagged=result["is_flagged"],
        model_version=result["model_version"],
        reasons=result["reasons"],
    )
    db.add(pred_rec)
    db.flush()

    if pred_rec.is_flagged:
        db.add(ReviewRecord(prediction_id=pred_rec.id, status="pending"))

    db.commit()
    db.refresh(pred_rec)

    return ScoreResponse(
        prediction_id=pred_rec.id,
        transaction_id=pred_rec.transaction_id,
        score=pred_rec.score,
        threshold_used=pred_rec.threshold_used,
        is_flagged=pred_rec.is_flagged,
        model_version=pred_rec.model_version,
        reasons=[ReasonItem(**r) for r in pred_rec.reasons],
    )


@app.get("/alerts", response_model=AlertsResponse)
def list_alerts(
    only_flagged: bool = Query(default=True),
    status: Literal["all", "pending", "confirmed_fraud", "false_alarm"] | None = Query(default=None),
    min_score: float = Query(default=0.0, ge=0.0, le=1.0),
    search: Optional[str] = Query(default=None, max_length=128),
    limit: int = Query(default=100, ge=1, le=500),
    db: Session = Depends(get_db),
) -> AlertsResponse:
    query = (
        db.query(PredictionRecord, TransactionRecord, ReviewRecord)
        .join(TransactionRecord, PredictionRecord.transaction_pk == TransactionRecord.id)
        .outerjoin(ReviewRecord, PredictionRecord.id == ReviewRecord.prediction_id)
        .filter(PredictionRecord.score >= min_score)
    )
    if only_flagged:
        query = query.filter(PredictionRecord.is_flagged.is_(True))
    if status and status != "all":
        if status == "pending":
            query = query.filter((ReviewRecord.status == "pending") | (ReviewRecord.id.is_(None)))
        else:
            query = query.filter(ReviewRecord.status == status)
    if search:
        term = search.strip()
        if term.isascii() and term.isdigit():
            val = int(term)
            if val > 2_147_483_647:
                return AlertsResponse(count=0, alerts=[])
            query = query.filter(
                (PredictionRecord.transaction_id == val) | (TransactionRecord.card1 == val)
            )
        elif term:
            query = query.filter(TransactionRecord.p_emaildomain.icontains(term, autoescape=True))

    rows = query.order_by(desc(PredictionRecord.score), PredictionRecord.id).limit(limit).all()

    alerts: list[AlertItem] = []
    for pred, tx, rev in rows:
        alerts.append(
            AlertItem(
                prediction_id=pred.id,
                transaction_id=pred.transaction_id,
                transaction_dt=tx.transaction_dt,
                transaction_amt=tx.transaction_amt,
                card1=tx.card1,
                p_emaildomain=tx.p_emaildomain,
                score=pred.score,
                threshold_used=pred.threshold_used,
                is_flagged=pred.is_flagged,
                model_version=pred.model_version,
                reasons=[ReasonItem(**r) for r in (pred.reasons or [])],
                review_status=rev.status if rev else "pending",
                reviewer=rev.reviewer if rev else None,
                notes=rev.notes if rev else None,
                updated_at=rev.updated_at if rev else None,
            )
        )
    return AlertsResponse(count=len(alerts), alerts=alerts)


@app.patch("/alerts/{alert_id}", response_model=ReviewUpdateResponse)
def update_alert_review(
    alert_id: int,
    payload: ReviewUpdateRequest,
    db: Session = Depends(get_db),
) -> ReviewUpdateResponse:
    pred = db.query(PredictionRecord).filter(PredictionRecord.id == alert_id).first()
    if pred is None:
        raise HTTPException(status_code=404, detail=f"Alert {alert_id} not found")

    now = datetime.now(timezone.utc)
    rev = db.query(ReviewRecord).filter(ReviewRecord.prediction_id == alert_id).first()
    if rev is None:
        rev = ReviewRecord(
            prediction_id=alert_id,
            status=payload.status,
            reviewer=payload.reviewer,
            notes=payload.notes,
            updated_at=now,
        )
        db.add(rev)
    else:
        rev.status = payload.status
        rev.reviewer = payload.reviewer
        rev.notes = payload.notes
        rev.updated_at = now

    db.commit()
    db.refresh(rev)

    return ReviewUpdateResponse(
        prediction_id=pred.id,
        transaction_id=pred.transaction_id,
        status=rev.status,
        reviewer=rev.reviewer,
        notes=rev.notes,
        updated_at=rev.updated_at,
    )
