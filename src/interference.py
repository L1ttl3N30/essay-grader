import logging
import os
import threading
from typing import Dict, Any

import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

from .rubric_loader import RubricConfig, load_rubric_config, compute_overall_score
from .feedback_generator import FeedbackGenerator
from .utils import get_device, load_json

logger = logging.getLogger(__name__)


class EssayScorer:
    """
    Offline-capable essay scoring engine.

    Responsibilities:
    - Load model, tokenizer, rubric for a given version directory.
    - score_essay(text) -> metric scores + overall.
    - generate_feedback(...) -> human-readable feedback.
    """

    def __init__(
        self,
        model_dir: str,
        rubric_path: str,
        feedback_rules_path: str,
        model_version: str,
    ) -> None:
        self.model_dir = model_dir
        self.rubric_path = rubric_path
        self.feedback_rules_path = feedback_rules_path
        self.model_version = model_version

        self.device = get_device()
        self._lock = threading.Lock()

        self.rubric: RubricConfig = load_rubric_config(self.rubric_path)
        self.feedback_generator = FeedbackGenerator(
            feedback_rules_path=self.feedback_rules_path,
            model_version=self.model_version,
        )

        logger.info("Loading model for version '%s' from %s", model_version, model_dir)
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_dir)
        self.model = AutoModelForSequenceClassification.from_pretrained(self.model_dir)
        self.model.to(self.device)
        self.model.eval()

        metadata_path = os.path.join(self.model_dir, "metadata.json")
        if os.path.exists(metadata_path):
            self.metadata = load_json(metadata_path)
        else:
            self.metadata = {"model_version": self.model_version}
        logger.info("Model '%s' loaded on device %s", self.model_version, self.device)

    def score_essay(self, essay_text: str) -> Dict[str, Any]:
        """
        Run inference on a single essay text.
        Returns:
          {
            "metrics": {metric_id: float_score},
            "overall_score": float,
          }
        """
        if not isinstance(essay_text, str) or not essay_text.strip():
            raise ValueError("essay_text must be a non-empty string")

        with self._lock:
            encoded = self.tokenizer(
                essay_text,
                padding=True,
                truncation=True,
                max_length=512,
                return_tensors="pt",
            ).to(self.device)

            with torch.no_grad():
                outputs = self.model(**encoded)
                logits = outputs.logits

            # For regression with multiple metrics, logits shape: (1, num_metrics)
            scores_tensor = logits[0].detach().cpu()
            scores_list = scores_tensor.tolist()

        metric_scores: Dict[str, float] = {}
        for idx, metric_cfg in enumerate(self.rubric.metrics):
            if idx < len(scores_list):
                metric_scores[metric_cfg.id] = float(scores_list[idx])
            else:
                metric_scores[metric_cfg.id] = 0.0

        overall_score = compute_overall_score(metric_scores, self.rubric)
        return {
            "metrics": metric_scores,
            "overall_score": overall_score,
        }

    def generate_feedback(self, scores: Dict[str, Any]) -> str:
        metric_scores = scores.get("metrics", {})
        overall_score = scores.get("overall_score", 0.0)
        return self.feedback_generator.generate_feedback(metric_scores, overall_score)
