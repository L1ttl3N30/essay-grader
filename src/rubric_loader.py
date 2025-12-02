from dataclasses import dataclass
from typing import Dict, List

from .utils import load_yaml


@dataclass
class MetricConfig:
    id: str
    weight: float


@dataclass
class RubricConfig:
    min_score: float
    max_score: float
    metrics: List[MetricConfig]
    overall_method: str


def load_rubric_config(path: str) -> RubricConfig:
    data = load_yaml(path)
    scale = data.get("scale", {})
    metrics_raw = data.get("metrics", [])
    overall = data.get("overall", {})

    metrics: List[MetricConfig] = []
    for m in metrics_raw:
        metrics.append(MetricConfig(id=m["id"], weight=float(m["weight"])))

    return RubricConfig(
        min_score=float(scale.get("min_score", 0.0)),
        max_score=float(scale.get("max_score", 9.0)),
        metrics=metrics,
        overall_method=overall.get("method", "weighted_average"),
    )


def compute_overall_score(metric_scores: Dict[str, float], rubric: RubricConfig) -> float:
    """
    Compute overall score according to rubric.
    Currently supports only weighted_average.
    """
    if rubric.overall_method != "weighted_average":
        raise ValueError(f"Unsupported overall method: {rubric.overall_method}")

    total_weight = 0.0
    weighted_sum = 0.0
    for m in rubric.metrics:
        score = metric_scores.get(m.id)
        if score is None:
            continue
        weighted_sum += score * m.weight
        total_weight += m.weight

    if total_weight == 0.0:
        return 0.0

    overall = weighted_sum / total_weight
    # Clamp to scale
    if overall < rubric.min_score:
        overall = rubric.min_score
    if overall > rubric.max_score:
        overall = rubric.max_score
    return overall
