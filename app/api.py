import sys
import threading
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Annotated

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, StringConstraints

from app.dashboard_api import router as dashboard_router, warm_caches

from src.database import initialize_database
from src.scoring import (
    MODEL_PATH,
    InvalidTransactionError,
    ModelNotTrainedError,
    score_transaction,
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    initialize_database()
    threading.Thread(target=warm_caches, daemon=True).start()
    yield


app = FastAPI(
    title="Fraud-Ring Risk API",
    version="1.0.0",
    description="Defense-only advisory fraud-risk scoring API",
    lifespan=lifespan,
)

# Read-only endpoints for the React dashboard (see app/dashboard_api.py).
app.include_router(dashboard_router)


@app.exception_handler(RequestValidationError)
async def validation_error_handler(request: Request, exc: RequestValidationError):
    """
    Same 422 shape FastAPI normally sends ({"detail": [{loc, msg, type}]}),
    but WITHOUT echoing the rejected input back.

    The default handler includes the raw value in the response. When a
    client sends amount = NaN or -Infinity (Python's JSON parser accepts
    those tokens), that value cannot be written back as JSON, so building
    the error response itself crashed and the caller got an unhandled
    HTTP 500 instead of a clean 422.
    """
    errors = [
        {"loc": list(e.get("loc", ())), "msg": e.get("msg", "Invalid value"), "type": e.get("type", "value_error")}
        for e in exc.errors()
    ]
    return JSONResponse(status_code=422, content={"detail": errors})


# An identifier is trimmed first and must still be non-empty, so "   " is
# rejected and " user1 " is stored as "user1".
Identifier = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class TransactionRequest(BaseModel):
    transaction_id: str | None = None
    timestamp: datetime | None = None

    user_id: Identifier
    device_id: Identifier
    ip_id: Identifier
    merchant_id: Identifier

    amount: float = Field(gt=0)


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model_available": MODEL_PATH.exists(),
        "service": "real-time-risk-manager"
    }


@app.post("/transactions")
def score_transaction_endpoint(transaction: TransactionRequest):
    """
    Scores one transaction, persists it, and returns an advisory
    action (allow / review / step_up). This is the one scoring
    pipeline the dashboard's live-transaction form also calls directly
    (see src/scoring.py) -- there is exactly one place model + graph +
    rule scores get combined into a decision.
    """
    try:
        return score_transaction(transaction.model_dump())
    except InvalidTransactionError as error:
        raise HTTPException(status_code=400, detail=str(error))
    except ModelNotTrainedError as error:
        raise HTTPException(status_code=503, detail=str(error))
    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Could not score transaction: {error}"
        )


@app.get("/transactions", include_in_schema=False)
def transactions_wrong_method():
    # Without this, the static-file mount below catches GET /transactions
    # and answers 404, hiding the fact that the route exists but needs POST.
    raise HTTPException(
        status_code=405,
        detail="Method Not Allowed: use POST /transactions",
        headers={"Allow": "POST"},
    )


# Serve the built React dashboard (frontend/dist) at "/". Registered last so
# every API route above takes precedence. Skipped if the build is absent, so
# the API still runs on its own.
FRONTEND_DIST = PROJECT_ROOT / "frontend" / "dist"
if FRONTEND_DIST.exists():
    app.mount("/", StaticFiles(directory=FRONTEND_DIST, html=True), name="frontend")
