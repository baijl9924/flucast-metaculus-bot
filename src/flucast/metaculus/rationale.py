"""Concise, data-cited rationale formatter for Metaculus forecast records."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ForecastRecord:
    post_id: int
    question_id: int
    post_title: str
    label: str
    qtype: str
    model_name: str
    summary: str
    payload: dict[str, Any]
    metadata: dict[str, Any]
    close_time: str | None = None
    unit: str = ""
    quantiles: dict[str, str] | None = None
    probabilities: dict[str, float] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "post_id": self.post_id,
            "question_id": self.question_id,
            "post_title": self.post_title,
            "label": self.label,
            "qtype": self.qtype,
            "model_name": self.model_name,
            "summary": self.summary,
            "close_time": self.close_time,
            "unit": self.unit,
            "quantiles": self.quantiles,
            "probabilities": self.probabilities,
            "metadata": self.metadata,
            "payload": self.payload,
        }


def format_post_comment(records: list[ForecastRecord], as_of_date: str) -> str:
    """Format a compact plain-prose rationale comment for one Metaculus post."""
    lines = [f"Model update ({as_of_date}, flucast-metaculus-bot):"]
    for rec in records:
        tag = f" ({rec.label})" if rec.label else ""
        lines.append(f"- {rec.model_name}{tag}: {rec.summary}")
    return "\n".join(lines)
