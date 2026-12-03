from contextlib import asynccontextmanager
import logging
from pathlib import Path
import pickle
from typing import Any

from fastapi import FastAPI, HTTPException, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
import numpy as np
import pandas as pd
import uvicorn

from recommender import classify_risk, generate_interventions
from schemas import HealthResponse, PredictionResponse, StudentInput

logger = logging.getLogger("uvicorn.error")
BASE_DIR = Path(__file__).resolve().parent
BUNDLE_PATH = BASE_DIR / "student_performance_bundle.pkl"
FRONTEND_PATH = BASE_DIR / "index.html"


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the pickled ML bundle once at startup."""
    app.state.bundle = None
    if not BUNDLE_PATH.exists():
        logger.error("Model bundle not found at %s", BUNDLE_PATH)
    else:
        try:
            with BUNDLE_PATH.open("rb") as f:
                bundle: dict[str, Any] = pickle.load(f)

            required_keys = {"model", "features", "importance"}
            missing = required_keys - set(bundle.keys())
            if missing:
                raise ValueError(f"Pickle bundle missing keys: {missing}")

            app.state.bundle = bundle
            logger.info("Loaded model bundle (%d features)", len(bundle["features"]))
        except Exception as exc:
            logger.exception("Failed to load model bundle: %s", exc)
    yield
    app.state.bundle = None


app = FastAPI(
    title="Student Performance Predictor & Early Intervention API",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)


@app.get("/", include_in_schema=False)
def serve_frontend():
    if not FRONTEND_PATH.exists():
        raise HTTPException(status_code=404, detail="index.html not found.")
    return FileResponse(FRONTEND_PATH)


@app.get("/health", response_model=HealthResponse, tags=["System"])
def health_check(request: Request) -> HealthResponse:
    bundle = request.app.state.bundle
    loaded = bundle is not None
    return HealthResponse(
        status="ok" if loaded else "degraded",
        model_loaded=loaded,
        expected_features=len(bundle["features"]) if loaded else 0,
    )


@app.get("/importance", tags=["System"])
def get_feature_importance(request: Request) -> dict[str, float]:
    bundle = request.app.state.bundle
    if bundle is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model bundle is not loaded.",
        )
    # Return top features sorted descending
    sorted_imp = dict(
        sorted(bundle["importance"].items(), key=lambda item: item[1], reverse=True)
    )
    return {k: round(float(v), 4) for k, v in sorted_imp.items()}


@app.post("/predict", response_model=PredictionResponse, tags=["Prediction"])
def predict_performance(payload: StudentInput, request: Request) -> PredictionResponse:
    bundle = request.app.state.bundle
    if bundle is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model bundle is not loaded. Verify student_performance_bundle.pkl exists.",
        )

    model = bundle["model"]
    features: list[str] = bundle["features"]
    importance_map: dict[str, float] = bundle["importance"]

    student_dict = payload.model_dump()
    try:
        student_df = pd.DataFrame([student_dict])[features]
        raw_pred = float(model.predict(student_df)[0])
        predicted_score = round(float(np.clip(raw_pred, 0.0, 100.0)), 2)
    except Exception as exc:
        logger.exception("Inference error: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Prediction failed during model inference.",
        ) from exc

    risk_status = classify_risk(predicted_score)
    suggestions = generate_interventions(
        model=model,
        student_df=student_df,
        student_payload=student_dict,
        base_score=predicted_score,
        importance_map=importance_map,
        top_n=4,
    )

    return PredictionResponse(
        predicted_exam_score=predicted_score,
        risk_status=risk_status,
        suggestions=suggestions,
    )


if __name__ == "__main__":
    print("\n>>> App running! Open http://127.0.0.1:8000 in your browser <<<\n")
    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=True)