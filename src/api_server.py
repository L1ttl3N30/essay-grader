import logging
import os
from typing import Dict, Any, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from fastapi.middleware.cors import CORSMiddleware

from .inference import EssayScorer
from .utils import setup_logging, timed

logger = logging.getLogger(__name__)


class ScoreRequest(BaseModel):
    essay_text: str = Field(..., description="Essay text to score.")
    model_version: str = Field(
        default="v1",
        description="Model version (subdirectory under models/).",
    )


class ScoreResponse(BaseModel):
    model_version: str
    metrics: Dict[str, float]
    overall_score: float
    feedback: str


def discover_models(base_dir: str) -> Dict[str, str]:
    """
    Return a mapping from model_version to model directory path.
    """
    model_map: Dict[str, str] = {}
    if not os.path.isdir(base_dir):
        return model_map

    for name in os.listdir(base_dir):
        candidate = os.path.join(base_dir, name)
        if os.path.isdir(candidate):
            # Require config files to treat as a model
            model_bin = os.path.join(candidate, "config.json")
            if os.path.exists(model_bin):
                model_map[name] = candidate
    return model_map


def create_app() -> FastAPI:
    setup_logging()
    logger.info("Initializing Essay AI API")

    app = FastAPI(title="Essay Scoring AI API", version="1.0.0")

    # Simple CORS setup (adjust origins for production)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    model_base_dir = os.environ.get("ESSAY_AI_MODEL_BASE", "models")
    rubric_path = os.environ.get("ESSAY_AI_RUBRIC_PATH", "configs/rubric.yaml")
    feedback_rules_path = os.environ.get(
        "ESSAY_AI_FEEDBACK_RULES_PATH", "configs/feedback_rules.yaml"
    )

    logger.info("Model base dir: %s", model_base_dir)
    logger.info("Rubric path: %s", rubric_path)
    logger.info("Feedback rules path: %s", feedback_rules_path)

    model_dirs = discover_models(model_base_dir)
    if not model_dirs:
        logger.warning(
            "No models discovered under '%s'. API will start but scoring will fail "
            "until a model is trained and saved.",
            model_base_dir,
        )

    scorers: Dict[str, EssayScorer] = {}

    for version, path in model_dirs.items():
        try:
            scorer = EssayScorer(
                model_dir=path,
                rubric_path=rubric_path,
                feedback_rules_path=feedback_rules_path,
                model_version=version,
            )
            scorers[version] = scorer
            logger.info("Loaded model version '%s' from %s", version, path)
        except Exception as e:
            logger.exception("Failed to load model version '%s': %s", version, e)

    @app.get("/health", summary="Health check")
    def health() -> Dict[str, Any]:
        return {
            "status": "ok",
            "available_models": list(scorers.keys()),
        }

    @app.post("/api/score", response_model=ScoreResponse)
    def score(req: ScoreRequest) -> ScoreResponse:
        logger.info(
            "Received scoring request for model_version=%s", req.model_version
        )

        scorer: Optional[EssayScorer] = scorers.get(req.model_version)
        if scorer is None:
            raise HTTPException(
                status_code=404,
                detail=f"Model version '{req.model_version}' not found",
            )

        with timed(f"score_{req.model_version}"):
            try:
                scores = scorer.score_essay(req.essay_text)
                feedback = scorer.generate_feedback(scores)
            except ValueError as ve:
                raise HTTPException(status_code=400, detail=str(ve)) from ve
            except Exception as e:
                logger.exception("Error during scoring: %s", e)
                raise HTTPException(
                    status_code=500,
                    detail="Error during scoring",
                ) from e

        return ScoreResponse(
            model_version=req.model_version,
            metrics=scores["metrics"],
            overall_score=scores["overall_score"],
            feedback=feedback,
        )

    return app


app = create_app()
