"""Numeric gates from the Phase 5 checklist."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

TARGET_FAITHFULNESS = 0.90
TARGET_ANSWER_RELEVANCY = 0.85
TARGET_CONTEXT_PRECISION = 0.85
RETRIEVAL_BUDGET_MS = 2000.0


@dataclass(frozen=True)
class BenchmarkReport:
    sample_count: int
    faithfulness: float
    answer_relevancy: float
    context_precision: float
    context_recall: float
    retrieval_ms: float | None = None

    def targets_met(self) -> bool:
        if self.retrieval_ms is None or _missing(self.retrieval_ms):
            return False
        gated = (self.faithfulness, self.answer_relevancy, self.context_precision)
        if any(_missing(score) for score in gated):
            return False
        return (
            self.faithfulness > TARGET_FAITHFULNESS
            and self.answer_relevancy > TARGET_ANSWER_RELEVANCY
            and self.context_precision > TARGET_CONTEXT_PRECISION
            and self.retrieval_ms < RETRIEVAL_BUDGET_MS
        )

    def to_json(self) -> str:
        payload = {key: _json_value(value) for key, value in asdict(self).items()}
        payload["targets_met"] = self.targets_met()
        payload["targets"] = {
            "faithfulness": TARGET_FAITHFULNESS,
            "answer_relevancy": TARGET_ANSWER_RELEVANCY,
            "context_precision": TARGET_CONTEXT_PRECISION,
            "retrieval_ms": RETRIEVAL_BUDGET_MS,
        }
        return json.dumps(payload, indent=2, allow_nan=False)


def _missing(value: float) -> bool:
    return math.isnan(value)


def _json_value(value: object) -> object:
    if isinstance(value, float) and math.isnan(value):
        return None
    return value


def write_report(report: BenchmarkReport, path: str | Path) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(report.to_json() + "\n", encoding="utf-8")
