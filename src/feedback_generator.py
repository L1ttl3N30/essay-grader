from typing import Dict, Any, List

from .utils import load_yaml


class FeedbackGenerator:
    """
    Generates human-readable feedback from metric scores using
    YAML-based rules.
    """

    def __init__(self, feedback_rules_path: str, model_version: str = "v1") -> None:
        self.rules = load_yaml(feedback_rules_path)
        self.model_version = model_version

    def _select_level_text(self, metric_id: str, score: float) -> str:
        metrics_rules = self.rules.get("metrics", {})
        metric_cfg = metrics_rules.get(metric_id)
        if not metric_cfg:
            return "No specific feedback rule defined for this metric."

        levels: List[Dict[str, Any]] = metric_cfg.get("levels", [])
        for lvl in levels:
            min_v = float(lvl.get("min", 0.0))
            max_v = float(lvl.get("max", 9.0))
            if min_v <= score <= max_v:
                return lvl.get("text", "")
        return "No matching feedback level found."

    def _select_overall_text(self, overall_score: float) -> str:
        overall_cfg = self.rules.get("overall", {})
        levels: List[Dict[str, Any]] = overall_cfg.get("levels", [])
        for lvl in levels:
            min_v = float(lvl.get("min", 0.0))
            max_v = float(lvl.get("max", 9.0))
            if min_v <= overall_score <= max_v:
                return lvl.get("text", "")
        return "No overall feedback rule matched."

    def generate_feedback(
        self, metric_scores: Dict[str, float], overall_score: float
    ) -> str:
        """
        Returns a multi-line feedback string.
        """
        templates = self.rules.get("general_templates", {})
        header = templates.get(
            "header", "Automated Essay Feedback (Model: {model_version})"
        ).format(model_version=self.model_version)
        metric_line_tpl = templates.get(
            "metric_line", "- {metric_name}: {score:.1f} — {comment}"
        )
        overall_line_tpl = templates.get(
            "overall_line",
            "Overall Score: {overall:.1f}/9.0 — {comment}",
        )
        closing = templates.get(
            "closing",
            "Use this feedback together with human review for important decisions.",
        )

        lines: List[str] = [header, ""]

        # Per-metric lines
        for metric_id, score in metric_scores.items():
            comment = self._select_level_text(metric_id, score)
            pretty_name = metric_id.replace("_", " ").title()
            lines.append(
                metric_line_tpl.format(
                    metric_name=pretty_name, score=score, comment=comment
                )
            )

        lines.append("")
        # Overall line
        overall_comment = self._select_overall_text(overall_score)
        lines.append(
            overall_line_tpl.format(overall=overall_score, comment=overall_comment)
        )
        lines.append("")
        lines.append(closing)

        return "\n".join(lines)
